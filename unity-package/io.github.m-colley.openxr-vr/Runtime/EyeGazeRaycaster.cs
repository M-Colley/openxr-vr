using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR;

namespace OpenXrPedestrian
{
    /// <summary>
    /// 90-120 Hz OpenXR Eye Gaze Interaction raycaster resolving semantic VRU fixation targets
    /// (`cav`, `phone`, `signal`, `crosswalk`) and computing head-yaw scanning velocity.
    /// </summary>
    [DisallowMultipleComponent]
    public sealed class EyeGazeRaycaster : MonoBehaviour
    {
        [SerializeField] private Transform hmdFallbackTransform;
        [SerializeField] private LayerMask semanticFixationMask = ~0;
        [SerializeField] private float maxRaycastDistanceM = 85.0f;

        public Vector3 GazeOriginWorld { get; private set; }
        public Vector3 GazeDirectionWorld { get; private set; } = Vector3.forward;
        public string CurrentHitActorId { get; private set; } = string.Empty;
        public float HeadYawVelocityRadS { get; private set; }
        public float EstimatedPupilDiameterMm { get; private set; } = 4.10f;

        private readonly List<InputDevice> _eyeDevices = new();
        private float _prevHeadYawRad;
        private bool _hasPrevYaw;

        private void Update()
        {
            UpdateOpenXrEyeRay();
            PerformSemanticRaycast();
            UpdateHeadScanningKinematics();
        }

        private void UpdateOpenXrEyeRay()
        {
            _eyeDevices.Clear();
            InputDevices.GetDevicesWithCharacteristics(InputDeviceCharacteristics.EyeTracking, _eyeDevices);

            if (_eyeDevices.Count > 0 && _eyeDevices[0].TryGetFeatureValue(CommonUsages.eyesData, out Eyes eyes))
            {
                if (eyes.TryGetFixationPoint(out Vector3 fixationPt) && hmdFallbackTransform != null)
                {
                    GazeOriginWorld = hmdFallbackTransform.position;
                    GazeDirectionWorld = (fixationPt - GazeOriginWorld).normalized;
                    return;
                }
            }

            if (hmdFallbackTransform != null)
            {
                GazeOriginWorld = hmdFallbackTransform.position;
                GazeDirectionWorld = hmdFallbackTransform.forward;
            }
            else
            {
                GazeOriginWorld = transform.position;
                GazeDirectionWorld = transform.forward;
            }
        }

        private void PerformSemanticRaycast()
        {
            if (Physics.Raycast(GazeOriginWorld, GazeDirectionWorld, out RaycastHit hit, maxRaycastDistanceM, semanticFixationMask))
            {
                CurrentHitActorId = hit.collider != null ? hit.collider.gameObject.name : string.Empty;
            }
            else
            {
                CurrentHitActorId = string.Empty;
            }
        }

        private void UpdateHeadScanningKinematics()
        {
            Transform refTf = hmdFallbackTransform != null ? hmdFallbackTransform : transform;
            float yawRad = refTf.eulerAngles.y * Mathf.Deg2Rad;
            if (_hasPrevYaw && Time.deltaTime > 1e-5f)
            {
                float delta = Mathf.DeltaAngle(_prevHeadYawRad * Mathf.Rad2Deg, yawRad * Mathf.Rad2Deg) * Mathf.Deg2Rad;
                HeadYawVelocityRadS = delta / Time.deltaTime;
            }
            _prevHeadYawRad = yawRad;
            _hasPrevYaw = true;
        }
    }
}
