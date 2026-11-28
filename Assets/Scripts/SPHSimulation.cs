
using System.Runtime.InteropServices;
using System.Text;
using UnityEngine;
using UnityEngine.Rendering;

public class SPHSimulation : MonoBehaviour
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

    [Header("Boundary")]
    [SerializeField] private Vector3 boundarySize =
        new Vector3(10f, 10f, 10f);

    [SerializeField] private Vector3 boundaryOffset =
        Vector3.zero;

    [SerializeField, Range(0f, 1f)]
    private float boundaryDamping = 0.5f;

    [Header("Rendering")]
    [SerializeField] private Mesh sphereMesh;
    [SerializeField] private Material particleMaterial;
    [SerializeField] private float particleDiameter = 0.1f;

    // Particle buffers
    private ComputeBuffer particleBufferA;
    private ComputeBuffer particleBufferB;

    // Current read/write buffers
    private ComputeBuffer readBuffer;
    private ComputeBuffer writeBuffer;

    // Other simulation buffers
    private ComputeBuffer particleMassesBuffer;
    private ComputeBuffer particlePressuresBuffer;
    private ComputeBuffer particleDensitiesBuffer;

    // Compute kernels
    private int kernel;
    private int pressureKernel;
    private int densityKernel;

    // Dispatch group counts
    private int kernelGroups;
    private int pressureGroups;
    private int densityGroups;

    private MaterialPropertyBlock renderProperties;

    private bool readbackPending;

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
        kernel = computeShader.FindKernel("CSMain");
        pressureKernel = computeShader.FindKernel("CalculatePressures");
        densityKernel = computeShader.FindKernel("CalculateDensities");

        InitializeParticles();

        // Get the correct dispatch group counts
        kernelGroups = GetDispatchGroups(kernel);
        pressureGroups = GetDispatchGroups(pressureKernel);
        densityGroups = GetDispatchGroups(densityKernel);

        renderProperties = new MaterialPropertyBlock();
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
        if (readBuffer == null || writeBuffer == null)
            return;

        float dt = Time.deltaTime * timeMultiplier /
                   simulationSubsteps;

        for (int step = 0; step < simulationSubsteps; step++)
        {
            SetSimulationParameters(dt);

            // Important: Rebind after every buffer swap.
            BindSimulationBuffers();

            computeShader.Dispatch(
                densityKernel, densityGroups, 1, 1
            );

            computeShader.Dispatch(
                pressureKernel, pressureGroups, 1, 1
            );

            computeShader.Dispatch(
                kernel, kernelGroups, 1, 1
            );

            SwapParticleBuffers();
        }

        if (logParticles && !readbackPending)
        {
            readbackPending = true;
            AsyncGPUReadback.Request(readBuffer, ReadParticles);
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
            densityKernel, "_ParticlesRead", readBuffer
        );

        computeShader.SetBuffer(
            densityKernel, "_Masses", particleMassesBuffer
        );

        computeShader.SetBuffer(
            densityKernel, "_Densities", particleDensitiesBuffer
        );

        // Pressure kernel
        computeShader.SetBuffer(
            pressureKernel, "_Densities", particleDensitiesBuffer
        );

        computeShader.SetBuffer(
            pressureKernel, "_Pressures", particlePressuresBuffer
        );

        // Main kernel
        computeShader.SetBuffer(
            kernel, "_ParticlesRead", readBuffer
        );

        computeShader.SetBuffer(
            kernel, "_ParticlesWrite", writeBuffer
        );

        computeShader.SetBuffer(
            kernel, "_Masses", particleMassesBuffer
        );

        computeShader.SetBuffer(
            kernel, "_Pressures", particlePressuresBuffer
        );

        computeShader.SetBuffer(
            kernel, "_Densities", particleDensitiesBuffer
        );
    }

    private void SwapParticleBuffers()
    {
        (readBuffer, writeBuffer) = (writeBuffer, readBuffer);
    }

    private void RenderParticles()
    {
        if (sphereMesh == null || particleMaterial == null)
            return;

        // Always render from the newest particle buffer
        renderProperties.SetBuffer("_Particles", readBuffer);

        renderProperties.SetFloat(
            "_ParticleDiameter",
            particleDiameter
        );

        RenderParams rp = new RenderParams(particleMaterial)
        {
            worldBounds = new Bounds(
                BoundaryCenter,
                boundarySize + Vector3.one * particleDiameter * 2f
            ),

            matProps = renderProperties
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
        readbackPending = false;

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
        particleBufferA = new ComputeBuffer(
            particleCount,
            particleStride
        );

        particleBufferB = new ComputeBuffer(
            particleCount,
            particleStride
        );

        // Initialize both buffers with identical particle data
        particleBufferA.SetData(particles);
        particleBufferB.SetData(particles);

        // Start with A as read and B as write
        readBuffer = particleBufferA;
        writeBuffer = particleBufferB;

        // Initialize particle masses
        float[] masses = new float[particleCount];

        for (int i = 0; i < particleCount; i++)
        {
            masses[i] = 1f;
        }

        particleMassesBuffer = new ComputeBuffer(
            particleCount,
            sizeof(float)
        );

        particleMassesBuffer.SetData(masses);

        // Initialize pressure and density buffers
        particlePressuresBuffer = new ComputeBuffer(
            particleCount,
            sizeof(float)
        );

        particleDensitiesBuffer = new ComputeBuffer(
            particleCount,
            sizeof(float)
        );

        float[] pressures = new float[particleCount];
        float[] densities = new float[particleCount];

        particlePressuresBuffer.SetData(pressures);
        particleDensitiesBuffer.SetData(densities);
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
        ReleaseBuffer(ref particleBufferA);
        ReleaseBuffer(ref particleBufferB);

        ReleaseBuffer(ref particleMassesBuffer);
        ReleaseBuffer(ref particlePressuresBuffer);
        ReleaseBuffer(ref particleDensitiesBuffer);

        readBuffer = null;
        writeBuffer = null;
    }

    private static void ReleaseBuffer(ref ComputeBuffer buffer)
    {
        if (buffer == null)
            return;

        buffer.Release();
        buffer = null;
    }
}
