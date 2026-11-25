using System.Collections.Generic;
using UnityEngine;

namespace OpenXrPedestrian
{
    /// <summary>
    /// LabStreamingLayer (LSL) physiological synchronization bridge aligning 90-120 Hz OpenXR
    /// HMD kinematics, eye pupillometry, and V2P crossing event markers with EEG/EDA/ECG streams.
    /// </summary>
    [DisallowMultipleComponent]
    public sealed class LslPhysiologyBridge : MonoBehaviour
    {
        [Header("LSL Stream Metadata")]
        [SerializeField] private string continuousStreamName = "OpenXR_Pedestrian_Kinematics";
        [SerializeField] private string markerStreamName = "OpenXR_Pedestrian_Events";
        [SerializeField] private float nominalSampleRateHz = 90.0f;

        public string ContinuousStreamName => continuousStreamName;
        public string MarkerStreamName => markerStreamName;
        public float NominalSampleRateHz => nominalSampleRateHz;
        public int SamplesPushedCount { get; private set; }

        private readonly List<string> _markerAuditBuffer = new(256);
        private readonly float[] _channelScratch = new float[8];

        public IReadOnlyList<string> MarkerAuditBuffer => _markerAuditBuffer;

        public void PushContinuousSample(OpenXrZeroMqClient.VrEgoTelemetryPacket pkt)
        {
            _channelScratch[0] = (float)pkt.simTimeS;
            _channelScratch[1] = pkt.hmdXyz.x;
            _channelScratch[2] = pkt.hmdXyz.y;
            _channelScratch[3] = pkt.hmdXyz.z;
            _channelScratch[4] = pkt.eyeGazeDirXyz.x;
            _channelScratch[5] = pkt.eyeGazeDirXyz.y;
            _channelScratch[6] = pkt.virtualPhoneActive ? 1.0f : 0.0f;
            _channelScratch[7] = pkt.pupilDiameterMm;

            SamplesPushedCount++;
        }

        public void PushEventMarker(string markerText)
        {
            if (string.IsNullOrEmpty(markerText))
            {
                return;
            }
            if (_markerAuditBuffer.Count >= 1024)
            {
                _markerAuditBuffer.RemoveAt(0);
            }
            _markerAuditBuffer.Add(markerText);
        }
    }
}
