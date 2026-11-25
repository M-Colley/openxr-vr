using UnityEngine;
using UnityEngine.XR;

namespace OpenXrPedestrian
{
    /// <summary>
    /// Interactive OpenXR right-hand virtual smartphone controller tracking dual-task attention
    /// (`ON_PHONE` vs `ON_ROAD`) and delivering LogNormal-latency V2P haptic look-up alerts.
    /// </summary>
    [DisallowMultipleComponent]
    public sealed class VirtualSmartphoneController : MonoBehaviour
    {
        [Header("Tracking Transforms")]
        [SerializeField] private Transform hmdTransform;
        [SerializeField] private Transform phoneScreenTransform;

        [Header("Attention & Haptic Thresholds")]
        [SerializeField] private float maxGlanceConeAngleDeg = 26.0f;
        [SerializeField] private float minHeadPitchDownDeg = 20.0f;
        [SerializeField] private XRNode controllerHand = XRNode.RightHand;
        [SerializeField] [Range(0f, 1f)] private float urgentHapticAmplitude = 0.85f;
        [SerializeField] private float urgentHapticDurationS = 0.28f;

        public bool IsLookingAtPhone { get; private set; }
        public float HeadPitchDeg { get; private set; }
        public bool LastAlertSafeToCross { get; private set; } = true;
        public float LastAlertTtcSeconds { get; private set; } = 99.0f;

        private void Update()
        {
            if (hmdTransform == null || phoneScreenTransform == null)
            {
                IsLookingAtPhone = false;
                return;
            }

            Vector3 toPhone = (phoneScreenTransform.position - hmdTransform.position).normalized;
            float coneAngle = Vector3.Angle(hmdTransform.forward, toPhone);

            float rawPitch = hmdTransform.eulerAngles.x;
            HeadPitchDeg = rawPitch > 180f ? rawPitch - 360f : rawPitch;

            IsLookingAtPhone = coneAngle <= maxGlanceConeAngleDeg && HeadPitchDeg >= minHeadPitchDownDeg;
        }

        public void HandleV2PAlert(OpenXrZeroMqClient.V2PAlertSnapshot alert)
        {
            LastAlertSafeToCross = alert.safeToCross;
            LastAlertTtcSeconds = alert.ttcSeconds;

            if (alert.hapticOverrideLookUp)
            {
                TriggerLookUpHapticImpulse(urgentHapticAmplitude, urgentHapticDurationS);
            }
        }

        public void TriggerLookUpHapticImpulse(float amplitude, float durationSeconds)
        {
            InputDevice device = InputDevices.GetDeviceAtXRNode(controllerHand);
            if (device.isValid && device.TryGetHapticCapabilities(out HapticCapabilities caps) && caps.supportsImpulse)
            {
                device.SendHapticImpulse(0u, Mathf.Clamp01(amplitude), Mathf.Max(0.02f, durationSeconds));
            }
        }
    }
}
