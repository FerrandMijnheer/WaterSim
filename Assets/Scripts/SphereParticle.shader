
Shader "Custom/SPHParticle"
{
    Properties
    {
        _Color ("Color", Color) = (0.1, 0.5, 1, 1)
        _ParticleDiameter ("Particle Diameter", Float) = 0.1
    }

    SubShader
    {
        Tags { "RenderPipeline" = "UniversalPipeline" }

        Pass
        {
            HLSLPROGRAM

            #pragma vertex vert
            #pragma fragment frag

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            struct Particle
            {
                float3 position;
                float3 velocity;
            };

            StructuredBuffer<Particle> _Particles;

            CBUFFER_START(UnityPerMaterial)
                float4 _Color;
                float _ParticleDiameter;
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
            };

            Varyings vert(Attributes input)
            {
                Varyings output;

                Particle p = _Particles[input.instanceID];

                float3 worldPosition =
                    p.position + input.positionOS * _ParticleDiameter;

                output.positionHCS =
                    TransformWorldToHClip(worldPosition);

                output.normal = input.normalOS;

                return output;
            }

            half4 frag(Varyings input) : SV_Target
            {
                float3 lightDirection = normalize(float3(0.4, 0.8, 0.3));

                float lighting =
                    saturate(dot(normalize(input.normal), lightDirection))
                    * 0.75 + 0.25;

                return half4(_Color.rgb * lighting, _Color.a);
            }

            ENDHLSL
        }
    }
}
