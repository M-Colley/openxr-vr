using UnityEngine;

namespace OpenXrPedestrian
{
    /// <summary>
    /// Procedural 3D HRTF-spatialized synthesizer for UN R138 Electric Vehicle AVAS (< 20 km/h)
    /// and ISO 23600 880 Hz Accessible Pedestrian Signal (APS) crosswalk beacons.
    /// </summary>
    [RequireComponent(typeof(AudioSource))]
    public sealed class SpatialAvasApsAudio : MonoBehaviour
    {
        public enum AcousticEmitterMode
        {
            UnR138VehicleAvas = 0,
            Iso23600ApsBeacon880Hz = 1
        }

        [Header("Emitter Mode")]
        [SerializeField] private AcousticEmitterMode emitterMode = AcousticEmitterMode.UnR138VehicleAvas;

        [Header("UN R138 AVAS Parameters")]
        [SerializeField] private bool avasEnabled = true;
        [SerializeField] private float vehicleSpeedMs = 4.2f;
        [SerializeField] private float baseFundamentalHz = 315.0f;

        [Header("880 Hz APS Crosswalk Beacon Parameters")]
        [SerializeField] private float apsCarrierHz = 880.0f;
        [SerializeField] private bool pedestrianWalkPhaseGreen;

        private AudioSource _audioSource;
        private double _phase1;
        private double _phase2;
        private double _envelopeTimerS;
        private int _sampleRateHz = 48000;

        private void Awake()
        {
            _audioSource = GetComponent<AudioSource>();
            _audioSource.spatialBlend = 1.0f; // Full 3D HRTF spatialization
            _audioSource.rolloffMode = AudioRolloffMode.Logarithmic;
            _audioSource.minDistance = 1.0f;
            _audioSource.maxDistance = 45.0f;
            _audioSource.loop = true;
            _sampleRateHz = AudioSettings.outputSampleRate > 0 ? AudioSettings.outputSampleRate : 48000;
        }

        public void ConfigureVehicleKinematics(float speedMs, bool enableAvas)
        {
            vehicleSpeedMs = Mathf.Max(0f, speedMs);
            avasEnabled = enableAvas;
        }

        public void ConfigureApsPhase(bool walkGreen)
        {
            pedestrianWalkPhaseGreen = walkGreen;
        }

        private void OnAudioFilterRead(float[] data, int channels)
        {
            double dt = 1.0 / _sampleRateHz;

            for (int i = 0; i < data.Length; i += channels)
            {
                float sample = 0f;
                if (emitterMode == AcousticEmitterMode.UnR138VehicleAvas)
                {
                    sample = SynthesizeUnR138AvasSample(dt);
                }
                else
                {
                    sample = SynthesizeAps880HzSample(dt);
                }

                for (int c = 0; c < channels; c++)
                {
                    data[i + c] = sample;
                }
            }
        }

        private float SynthesizeUnR138AvasSample(double dt)
        {
            // Quiet EV below 20 km/h (5.56 m/s) without AVAS drops by 12.5 dB (~0.24 linear amplitude)
            bool underCutoff = vehicleSpeedMs < 5.56f;
            float pitchShift = 1.0f + 0.08f * Mathf.Clamp(vehicleSpeedMs, 0f, 12f);
            double f1 = baseFundamentalHz * pitchShift;
            double f2 = f1 * 1.5; // Musical fifth two-tone chord required by UN R138

            _phase1 = (_phase1 + 2.0 * System.Math.PI * f1 * dt) % (2.0 * System.Math.PI);
            _phase2 = (_phase2 + 2.0 * System.Math.PI * f2 * dt) % (2.0 * System.Math.PI);

            float gain = (underCutoff && !avasEnabled) ? 0.04f : 0.22f;
            return gain * (0.65f * Mathf.Sin((float)_phase1) + 0.35f * Mathf.Sin((float)_phase2));
        }

        private float SynthesizeAps880HzSample(double dt)
        {
            _envelopeTimerS += dt;
            double chirpRateHz = pedestrianWalkPhaseGreen ? 10.0 : 1.0;
            double dutyCycle = pedestrianWalkPhaseGreen ? 0.45 : 0.12;
            double cyclePos = (_envelopeTimerS * chirpRateHz) % 1.0;

            if (cyclePos > dutyCycle)
            {
                return 0f;
            }

            _phase1 = (_phase1 + 2.0 * System.Math.PI * apsCarrierHz * dt) % (2.0 * System.Math.PI);
            return 0.28f * Mathf.Sign(Mathf.Sin((float)_phase1));
        }
    }
}
