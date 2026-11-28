Shader "Custom/SPHParticle"
{
    Properties
    {
        _Color ("Color", Color) = (0.1, 0.5, 1, 1)
        _ParticleDiameter ("Particle Diameter", Float) = 0.1
        _RestDensity ("Rest Density", Float) = 1
        _DensityMinRatio ("Density Min Ratio", Float) = 0.5
        _DensityMaxRatio ("Density Max Ratio", Float) = 1.5
    }

    SubShader
    {
        Tags
        {
            "RenderPipeline" = "UniversalPipeline"
        }

        Pass
        {
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex vert
            #pragma fragment frag

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            struct Particle
            {
                float3 position;
                float3 velocity;
            };

            StructuredBuffer<Particle> _Particles;
            StructuredBuffer<float> _Densities;

            CBUFFER_START(UnityPerMaterial)
                float4 _Color;
                float _ParticleDiameter;
                float _RestDensity;
                float _DensityMinRatio;
                float _DensityMaxRatio;
            CBUFFER_END

            struct Attributes
            {
                float3 positionOS : POSITION;
                float3 normalOS : NORMAL;
                uint instanceID : SV_InstanceID;
            };

            struct Varyings
            {
                float4 positionHCS : SV_POSITION;
                float3 normal : TEXCOORD0;
                float3 color : TEXCOORD1;
            };

            // blue -> cyan -> green -> yellow -> red
            float3 DensityGradient(float t)
            {
                t = saturate(t);
                float3 c0 = float3(0.0, 0.2, 1.0);
                float3 c1 = float3(0.0, 0.9, 1.0);
                float3 c2 = float3(0.0, 1.0, 0.2);
                float3 c3 = float3(1.0, 1.0, 0.0);
                float3 c4 = float3(1.0, 0.1, 0.0);

                if (t < 0.25) return lerp(c0, c1, t / 0.25);
                if (t < 0.50) return lerp(c1, c2, (t - 0.25) / 0.25);
                if (t < 0.75) return lerp(c2, c3, (t - 0.50) / 0.25);
                return lerp(c3, c4, (t - 0.75) / 0.25);
            }

            Varyings vert(Attributes input)
            {
                Varyings output;

                Particle p = _Particles[input.instanceID];

                float3 worldPosition =
                    p.position + input.positionOS * _ParticleDiameter;

                output.positionHCS = TransformWorldToHClip(worldPosition);
                output.normal = input.normalOS;

                float ratio = _Densities[input.instanceID] / max(_RestDensity, 1e-6);
                float t = (ratio - _DensityMinRatio)
                    / max(_DensityMaxRatio - _DensityMinRatio, 1e-6);
                output.color = DensityGradient(t);

                return output;
            }

            half4 frag(Varyings input) : SV_Target
            {
                float3 lightDirection = normalize(float3(0.4, 0.8, 0.3));

                float lighting =
                    saturate(dot(normalize(input.normal), lightDirection))
                    * 0.75 + 0.25;

                return half4(input.color * lighting, 1);
            }
            ENDHLSL
        }
    }
}