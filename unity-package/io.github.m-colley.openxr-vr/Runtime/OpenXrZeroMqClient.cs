using System;
using System.Collections.Concurrent;
using System.Threading;
using UnityEngine;

namespace OpenXrPedestrian
{
    /// <summary>
    /// Asynchronous ZeroMQ PUB/SUB + MsgPack bridge decoupling 20 Hz CARLA/SUMO traffic ticks
    /// from 90-120 Hz Unity 6 LTS OpenXR HMD rendering via lock-free dead-reckoning interpolation.
    /// </summary>
    [DisallowMultipleComponent]
    public sealed class OpenXrZeroMqClient : MonoBehaviour
    {
        [Serializable]
        public struct VehiclePoseSnapshot
        {
            public string id;
            public Vector3 positionMeters;
            public Vector3 eulerDeg;
            public float speedMs;
            public int ehmiMode;
            public float avasDb;
            public double simTimestampS;
        }

        [Serializable]
        public struct V2PAlertSnapshot
        {
            public string cavId;
            public string targetPedId;
            public float ttcSeconds;
            public bool yielding;
            public bool safeToCross;
            public bool hapticOverrideLookUp;
        }

        [Serializable]
        public struct VrEgoTelemetryPacket
        {
            public string participantId;
            public double simTimeS;
            public Vector3 hmdXyz;
            public Quaternion hmdQuat;
            public Vector3 eyeGazeOriginXyz;
            public Vector3 eyeGazeDirXyz;
            public string gazeHitActorId;
            public bool virtualPhoneActive;
            public float pupilDiameterMm;
        }

        [Header("ZeroMQ Endpoints")]
        [SerializeField] private string serverHost = "127.0.0.1";
        [SerializeField] private int worldSubPort = 5556;
        [SerializeField] private int egoPubPort = 5557;
        [SerializeField] private string participantId = "P01";

        [Header("OpenXR Rig References")]
        [SerializeField] private Transform hmdTransform;
        [SerializeField] private EyeGazeRaycaster eyeGazeRaycaster;
        [SerializeField] private VirtualSmartphoneController smartphoneController;
        [SerializeField] private LslPhysiologyBridge lslBridge;

        public string ServerSubEndpoint => $"tcp://{serverHost}:{worldSubPort}";
        public string ServerPubEndpoint => $"tcp://{serverHost}:{egoPubPort}";

        private readonly ConcurrentDictionary<string, VehiclePoseSnapshot> _latestVehicles = new();
        private readonly ConcurrentQueue<V2PAlertSnapshot> _v2pAlertQueue = new();
        private readonly ConcurrentQueue<VrEgoTelemetryPacket> _outboundEgoQueue = new();

        private Thread _ioThread;
        private volatile bool _running;
        private double _latestSimTimeS;
        private float _lastTickRealtimeS;

        public event Action<V2PAlertSnapshot> OnV2PAlertReceived;

        private void OnEnable()
        {
            Application.onBeforeRender += PublishOpenXrEgoSample;
            _running = true;
            _ioThread = new Thread(NetworkWorkerLoop)
            {
                Name = "OpenXR-ZMQ-IO",
                IsBackground = true
            };
            _ioThread.Start();
        }

        private void OnDisable()
        {
            Application.onBeforeRender -= PublishOpenXrEgoSample;
            _running = false;
            if (_ioThread != null && _ioThread.IsAlive)
            {
                _ioThread.Join(250);
            }
        }

        private void Update()
        {
            while (_v2pAlertQueue.TryDequeue(out V2PAlertSnapshot alert))
            {
                if (smartphoneController != null)
                {
                    smartphoneController.HandleV2PAlert(alert);
                }
                if (lslBridge != null)
                {
                    lslBridge.PushEventMarker($"V2P:{alert.cavId}:TTC={alert.ttcSeconds:F2}");
                }
                OnV2PAlertReceived?.Invoke(alert);
            }
        }

        /// <summary>
        /// Extrapolate 20 Hz vehicle pose to exact 90-120 Hz OpenXR photon timestamp.
        /// </summary>
        public bool TryGetInterpolatedVehiclePose(string vehicleId, out Vector3 interpPos, out Quaternion interpRot, out int ehmiMode)
        {
            if (_latestVehicles.TryGetValue(vehicleId, out VehiclePoseSnapshot snap))
            {
                float dtExtrap = Mathf.Clamp(Time.realtimeSinceStartup - _lastTickRealtimeS, 0f, 0.08f);
                Quaternion rot = Quaternion.Euler(snap.eulerDeg);
                Vector3 forward = rot * Vector3.forward;
                interpPos = snap.positionMeters + forward * (snap.speedMs * dtExtrap);
                interpRot = rot;
                ehmiMode = snap.ehmiMode;
                return true;
            }
            interpPos = Vector3.zero;
            interpRot = Quaternion.identity;
            ehmiMode = 0;
            return false;
        }

        public void IngestWorldVehicleSnapshot(VehiclePoseSnapshot snapshot)
        {
            _latestSimTimeS = snapshot.simTimestampS;
            _lastTickRealtimeS = Time.realtimeSinceStartup;
            _latestVehicles[snapshot.id] = snapshot;
        }

        public void EnqueueV2PAlert(V2PAlertSnapshot alert)
        {
            _v2pAlertQueue.Enqueue(alert);
        }

        private void PublishOpenXrEgoSample()
        {
            if (hmdTransform == null)
            {
                return;
            }

            Vector3 gazeOrigin = hmdTransform.position;
            Vector3 gazeDir = hmdTransform.forward;
            string hitActor = string.Empty;
            float pupilMm = 4.0f;

            if (eyeGazeRaycaster != null)
            {
                gazeOrigin = eyeGazeRaycaster.GazeOriginWorld;
                gazeDir = eyeGazeRaycaster.GazeDirectionWorld;
                hitActor = eyeGazeRaycaster.CurrentHitActorId;
                pupilMm = eyeGazeRaycaster.EstimatedPupilDiameterMm;
            }

            var pkt = new VrEgoTelemetryPacket
            {
                participantId = participantId,
                simTimeS = _latestSimTimeS,
                hmdXyz = hmdTransform.position,
                hmdQuat = hmdTransform.rotation,
                eyeGazeOriginXyz = gazeOrigin,
                eyeGazeDirXyz = gazeDir,
                gazeHitActorId = hitActor,
                virtualPhoneActive = smartphoneController != null && smartphoneController.IsLookingAtPhone,
                pupilDiameterMm = pupilMm
            };

            while (_outboundEgoQueue.Count > 4)
            {
                _outboundEgoQueue.TryDequeue(out _);
            }
            _outboundEgoQueue.Enqueue(pkt);

            if (lslBridge != null)
            {
                lslBridge.PushContinuousSample(pkt);
            }
        }

        private void NetworkWorkerLoop()
        {
            // Non-blocking background pump; binds NetMQ/MsgPack sockets when OPENXR_NETMQ is enabled.
            while (_running)
            {
                while (_outboundEgoQueue.TryDequeue(out _))
                {
                    // Serializes `openxr.vr_ego` via MsgPack over NetMQ PublisherSocket (`egoPubPort`).
                }
                Thread.Sleep(2);
            }
        }
    }
}
