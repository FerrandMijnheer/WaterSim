
using System.Runtime.InteropServices;
using System.Text;
using UnityEngine;
using UnityEngine.Rendering;

public class SphSimulation : MonoBehaviour
{
    [Header("Simulation")]
    [SerializeField] private ComputeShader computeShader;
    [SerializeField, Min(1)] private int particleCount = 1000;
    [SerializeField] private float particleSpacing = 0.2f;
    [SerializeField] private bool logParticles;
    [SerializeField] private float g = 9.81f;
    [SerializeField] private float standardDensity;
    [SerializeField] private float kStiffness;
    [SerializeField] private float hSmoothingRadius;
    [SerializeField] private float timeMultiplier = 1f;
    [SerializeField, Range(1, 16)]
    private int simulationSubsteps = 8;

    [SerializeField] private float mass;

    [Header("Boundary")]
    [SerializeField] private Vector3 boundarySize = new(10f, 10f, 10f);

    [SerializeField] private Vector3 boundaryOffset =
        Vector3.zero;

    [SerializeField, Range(0f, 1f)]
    private float boundaryDamping = 0.5f;

    [Header("Rendering")]
    [SerializeField] private Mesh sphereMesh;
    [SerializeField] private Material particleMaterial;
    [SerializeField] private float particleDiameter = 0.1f;

    // Particle buffers
    private ComputeBuffer _particleBufferA;
    private ComputeBuffer _particleBufferB;

    // Current read/write buffers
    private ComputeBuffer _readBuffer;
    private ComputeBuffer _writeBuffer;

    // Other simulation buffers
    private ComputeBuffer _particleMassesBuffer;
    private ComputeBuffer _particlePressuresBuffer;
    private ComputeBuffer _particleDensitiesBuffer;

    // Compute kernels
    private int _kernel;
    private int _pressureKernel;
    private int _densityKernel;

    // Dispatch group counts
    private int _kernelGroups;
    private int _pressureGroups;
    private int _densityGroups;

    private MaterialPropertyBlock _renderProperties;

    private bool _readbackPending;

    private Vector3 BoundaryCenter =>
        transform.position + boundaryOffset;

    private Vector3 BoundaryMin =>
        BoundaryCenter - boundarySize * 0.5f;

    private Vector3 BoundaryMax =>
        BoundaryCenter + boundarySize * 0.5f;

    [StructLayout(LayoutKind.Sequential)]
    private struct Particle
    {
        public Vector3 position;
        public Vector3 velocity;
    }

    private void Start()
    {
        if (computeShader == null)
        {
            Debug.LogError("Compute shader is missing.");
            enabled = false;
            return;
        }

        if (particleCount <= 0)
        {
            Debug.LogError("Particle count must be greater than zero.");
            enabled = false;
            return;
        }

        // Find compute kernels
        _kernel = computeShader.FindKernel("CSMain");
        _pressureKernel = computeShader.FindKernel("CalculatePressures");
        _densityKernel = computeShader.FindKernel("CalculateDensities");

        InitializeParticles();

        // Get the correct dispatch group counts
        _kernelGroups = GetDispatchGroups(_kernel);
        _pressureGroups = GetDispatchGroups(_pressureKernel);
        _densityGroups = GetDispatchGroups(_densityKernel);

        _renderProperties = new MaterialPropertyBlock();
    }

    private int GetDispatchGroups(int kernelIndex)
    {
        computeShader.GetKernelThreadGroupSizes(
            kernelIndex,
            out uint threadsX,
            out uint threadsY,
            out uint threadsZ
        );

        return Mathf.CeilToInt(
            particleCount / (float)threadsX
        );
    }


    private void Update()
    {
        if (_readBuffer == null || _writeBuffer == null)
            return;

        float dt = Time.deltaTime * timeMultiplier /
                   simulationSubsteps;

        for (int step = 0; step < simulationSubsteps; step++)
        {
            SetSimulationParameters(dt);

            // Important: Rebind after every buffer swap.
            BindSimulationBuffers();

            computeShader.Dispatch(
                _densityKernel, _densityGroups, 1, 1
            );

            computeShader.Dispatch(
                _pressureKernel, _pressureGroups, 1, 1
            );

            computeShader.Dispatch(
                _kernel, _kernelGroups, 1, 1
            );

            SwapParticleBuffers();
        }

        if (logParticles && !_readbackPending)
        {
            _readbackPending = true;
            AsyncGPUReadback.Request(_readBuffer, ReadParticles);
        }

        RenderParticles();
    }

    private void SetSimulationParameters(float dt)
    {
        computeShader.SetVector("_BoundsMin", BoundaryMin);
        computeShader.SetVector("_BoundsMax", BoundaryMax);

        computeShader.SetFloat("_BoundaryDamping", boundaryDamping);
        computeShader.SetFloat("_DeltaTime", dt);

        computeShader.SetFloat("_StandardDensity", standardDensity);
        computeShader.SetFloat("_kStiffness", kStiffness);

        computeShader.SetFloat("h", hSmoothingRadius);
        computeShader.SetFloat("g", g);

        computeShader.SetFloat(
            "_ParticleRadius", particleDiameter * 0.5f
        );

        computeShader.SetInt("_ParticleCount", particleCount);
    }

    private void BindSimulationBuffers()
    {
        // Density kernel
        computeShader.SetBuffer(
            _densityKernel, "_ParticlesRead", _readBuffer
        );

        computeShader.SetBuffer(
            _densityKernel, "_Masses", _particleMassesBuffer
        );

        computeShader.SetBuffer(
            _densityKernel, "_Densities", _particleDensitiesBuffer
        );

        // Pressure kernel
        computeShader.SetBuffer(
            _pressureKernel, "_Densities", _particleDensitiesBuffer
        );

        computeShader.SetBuffer(
            _pressureKernel, "_Pressures", _particlePressuresBuffer
        );

        // Main kernel
        computeShader.SetBuffer(
            _kernel, "_ParticlesRead", _readBuffer
        );

        computeShader.SetBuffer(
            _kernel, "_ParticlesWrite", _writeBuffer
        );

        computeShader.SetBuffer(
            _kernel, "_Masses", _particleMassesBuffer
        );

        computeShader.SetBuffer(
            _kernel, "_Pressures", _particlePressuresBuffer
        );

        computeShader.SetBuffer(
            _kernel, "_Densities", _particleDensitiesBuffer
        );
    }

    private void SwapParticleBuffers()
    {
        (_readBuffer, _writeBuffer) = (_writeBuffer, _readBuffer);
    }

    private void RenderParticles()
    {
        if (sphereMesh == null || particleMaterial == null)
            return;

        // Always render from the newest particle buffer
        _renderProperties.SetBuffer("_Particles", _readBuffer);

        _renderProperties.SetFloat(
            "_ParticleDiameter",
            particleDiameter
        );

        RenderParams rp = new RenderParams(particleMaterial)
        {
            worldBounds = new Bounds(
                BoundaryCenter,
                boundarySize + Vector3.one * particleDiameter * 2f
            ),

            matProps = _renderProperties
        };

        Graphics.RenderMeshPrimitives(
            rp,
            sphereMesh,
            0,
            particleCount
        );
    }

    private void ReadParticles(AsyncGPUReadbackRequest request)
    {
        _readbackPending = false;

        if (request.hasError)
        {
            Debug.LogWarning("Particle GPU readback failed.");
            return;
        }

        var particles = request.GetData<Particle>();

        StringBuilder output = new StringBuilder();

        for (int i = 0; i < particles.Length; i++)
        {
            output.Append($"Particle {i}: ");
            output.Append(particles[i].position);
            output.Append(" / ");
            output.Append(particles[i].velocity);
            output.AppendLine();
        }

        Debug.Log(output.ToString());
    }

    private void InitializeParticles()
    {
        Particle[] particles = new Particle[particleCount];

        int resolution = Mathf.CeilToInt(
            Mathf.Pow(particleCount, 1f / 3f)
        );

        for (int i = 0; i < particleCount; i++)
        {
            int x = i % resolution;
            int y = (i / resolution) % resolution;
            int z = i / (resolution * resolution);

            particles[i].position = transform.position + new Vector3(
                x * particleSpacing,
                y * particleSpacing,
                z * particleSpacing
            );

            particles[i].velocity = Vector3.zero;
        }

        int particleStride = Marshal.SizeOf<Particle>();

        // Create both particle buffers
        _particleBufferA = new ComputeBuffer(
            particleCount,
            particleStride
        );

        _particleBufferB = new ComputeBuffer(
            particleCount,
            particleStride
        );

        // Initialize both buffers with identical particle data
        _particleBufferA.SetData(particles);
        _particleBufferB.SetData(particles);

        // Start with A as read and B as write
        _readBuffer = _particleBufferA;
        _writeBuffer = _particleBufferB;

        // Initialize particle masses
        float[] masses = new float[particleCount];

        for (int i = 0; i < particleCount; i++)
        {
            masses[i] = mass;
        }

        _particleMassesBuffer = new ComputeBuffer(
            particleCount,
            sizeof(float)
        );

        _particleMassesBuffer.SetData(masses);

        // Initialize pressure and density buffers
        _particlePressuresBuffer = new ComputeBuffer(
            particleCount,
            sizeof(float)
        );

        _particleDensitiesBuffer = new ComputeBuffer(
            particleCount,
            sizeof(float)
        );

        float[] pressures = new float[particleCount];
        float[] densities = new float[particleCount];

        _particlePressuresBuffer.SetData(pressures);
        _particleDensitiesBuffer.SetData(densities);
    }

    private void OnDrawGizmos()
    {
        Gizmos.color = Color.white;

        Gizmos.DrawWireCube(
            BoundaryCenter,
            boundarySize
        );
    }

    private void OnDestroy()
    {
        ReleaseBuffer(ref _particleBufferA);
        ReleaseBuffer(ref _particleBufferB);

        ReleaseBuffer(ref _particleMassesBuffer);
        ReleaseBuffer(ref _particlePressuresBuffer);
        ReleaseBuffer(ref _particleDensitiesBuffer);

        _readBuffer = null;
        _writeBuffer = null;
    }

    private static void ReleaseBuffer(ref ComputeBuffer buffer)
    {
        if (buffer == null)
            return;

        buffer.Release();
        buffer = null;
    }
}
