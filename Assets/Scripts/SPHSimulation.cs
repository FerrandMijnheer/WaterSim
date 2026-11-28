using System;
using UnityEngine;
using System.Runtime.InteropServices;
using System.Text;
using UnityEngine.Rendering;

public class SPHSimulation : MonoBehaviour
{
    [Header("Simulation")]
    [SerializeField] private ComputeShader computeShader;
    [SerializeField] private int particleCount = 1000;
    [SerializeField] private float particleSpacing = 0.2f;
    [SerializeField] private bool logParticles;
    [SerializeField] private float g = 9.81f;
    [SerializeField] private float standardDensity;
    [SerializeField] private float kStiffness;
    [SerializeField] private float hSmoothingRadius;
    [SerializeField] private float timeMultiplier = 1;

    [Header("Boundary")]
    [SerializeField] private Vector3 boundarySize = new Vector3(10f, 10f, 10f);
    [SerializeField] private Vector3 boundaryOffset = Vector3.zero;

    [SerializeField, Range(0f, 1f)]
    private float boundaryDamping = 0.5f;
    
    [Header("Rendering")]
    [SerializeField] private Mesh sphereMesh;
    [SerializeField] private Material particleMaterial;
    [SerializeField] private float particleDiameter = 0.1f;

    ComputeBuffer particleBuffer;
    ComputeBuffer particleMassesBuffer;
    ComputeBuffer particlePressuresBuffer;
    ComputeBuffer particleDensitiesBuffer;
    int kernel;
    int pressureKernel;
    int densityKernel;

    MaterialPropertyBlock renderProperties;
    
    Vector3 BoundaryCenter => transform.position + boundaryOffset;
    Vector3 BoundaryMin => BoundaryCenter - boundarySize * 0.5f;
    Vector3 BoundaryMax => BoundaryCenter + boundarySize * 0.5f;

    [StructLayout(LayoutKind.Sequential)]
    struct Particle
    {
        public Vector3 position;
        public Vector3 velocity;
    }

    private void Update()
    {
        int groups = Mathf.CeilToInt(particleCount / 64f);
        
        computeShader.SetVector("_BoundsMin", BoundaryMin);
        computeShader.SetVector("_BoundsMax", BoundaryMax);
        computeShader.SetFloat("_BoundaryDamping", boundaryDamping);
        computeShader.SetFloat("_DeltaTime", Time.deltaTime * timeMultiplier);
        computeShader.SetFloat("_StandardDensity", standardDensity);
        computeShader.SetFloat("_kStiffness", kStiffness);
        computeShader.SetFloat("h",hSmoothingRadius);
        computeShader.SetInt("_ParticleCount", particleCount);
        computeShader.SetFloat("g", g);

        computeShader.Dispatch(densityKernel, groups, 1, 1);
        computeShader.Dispatch(pressureKernel, groups, 1, 1);
        computeShader.Dispatch(kernel, groups, 1, 1);

        if (logParticles)
        {
            AsyncGPUReadback.Request(particleBuffer, ReadParticles);
        }
        
        RenderParams rp = new RenderParams(particleMaterial)
        {
            worldBounds = new Bounds(
                transform.position,
                Vector3.one * 100f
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
    
    void ReadParticles(AsyncGPUReadbackRequest request)
    {
        if (request.hasError)
            return;

        var particles = request.GetData<Particle>();

        StringBuilder output = new StringBuilder();

        for (int i = 0; i < particles.Length; i++)
        {
            output.Append(
                $"Particle {i}: {particles[i].position}, "
            );
            output.Append(
                $"{particles[i].velocity} / "
            );
        }

        Debug.Log(output.ToString());
    }

    void Start()
    {
        kernel = computeShader.FindKernel("CSMain");
        pressureKernel = computeShader.FindKernel("CalculatePressures");
        densityKernel = computeShader.FindKernel("CalculateDensities");

        InitializeParticles();
        
        computeShader.SetBuffer(densityKernel, "_Particles", particleBuffer);
        computeShader.SetBuffer(densityKernel, "_Masses", particleMassesBuffer);
        computeShader.SetBuffer(densityKernel, "_Densities", particleDensitiesBuffer);

        computeShader.SetBuffer(pressureKernel, "_Densities", particleDensitiesBuffer);
        computeShader.SetBuffer(pressureKernel, "_Pressures", particlePressuresBuffer);

        computeShader.SetBuffer(kernel, "_Particles", particleBuffer);
        computeShader.SetBuffer(kernel, "_Masses", particleMassesBuffer);
        computeShader.SetBuffer(kernel, "_Pressures", particlePressuresBuffer);
        computeShader.SetBuffer(kernel, "_Densities", particleDensitiesBuffer);
        
        renderProperties = new MaterialPropertyBlock();

        renderProperties.SetBuffer("_Particles", particleBuffer);
        renderProperties.SetFloat("_ParticleDiameter", particleDiameter);
    }

    void InitializeParticles()
    {
        Particle[] particles = new Particle[particleCount];

        int resolution = Mathf.CeilToInt(
            Mathf.Pow(particleCount, 1f / 3f));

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

        int particleStride = sizeof(float) * 6;

        particleBuffer = new ComputeBuffer(
            particleCount,
            particleStride
        );

        particleBuffer.SetData(particles);
        
        float[] masses = new float[particleCount];

        for (int i = 0; i < particleCount; i++)
        {
            masses[i] = 1f;
        }

        int massesStride = sizeof(float);

        particleMassesBuffer = new ComputeBuffer(particleCount, massesStride);
        particleMassesBuffer.SetData(masses);

        particlePressuresBuffer = new ComputeBuffer(
            particleCount, sizeof(float));

        particleDensitiesBuffer = new ComputeBuffer(
            particleCount, sizeof(float));

        float[] pressures = new float[particleCount];
        float[] densities = new float[particleCount];

        for (int i = 0; i < particleCount; i++)
        {
            pressures[i] = 0f;
            densities[i] = standardDensity;
        }

        particlePressuresBuffer.SetData(pressures);
        particleDensitiesBuffer.SetData(densities);
        
        computeShader.SetBuffer(kernel, "_Masses", particleMassesBuffer);
        computeShader.SetBuffer(
            kernel,
            "_Particles",
            particleBuffer
        );
        computeShader.SetBuffer(kernel, "_Pressures", particlePressuresBuffer);
        computeShader.SetBuffer(kernel, "_Densities", particleDensitiesBuffer);
    }
    
    private void OnDrawGizmos()
    {
        Gizmos.color = Color.white;
        Gizmos.DrawWireCube(BoundaryCenter, boundarySize);
    }

    void OnDestroy()
    {
        particleBuffer?.Release();
        particleMassesBuffer?.Release();
        particlePressuresBuffer?.Release();
        particleDensitiesBuffer?.Release();
    }
}