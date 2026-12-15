import SphericalHarmonic;

struct VertexInput
{
    float3 position     : POSITION;
    float3 sh[16]        : SH;
}

struct VertexOutput
{
    float4 position     : SV_Position;
    float3 location     : LOCATION;
    float3 sh[16]        : SH;
    float size          : SV_PointSize;
}

struct Camera
{
    float3 position;
    float4x4 view;
    float4x4 projection;
}
ConstantBuffer<Camera> camera;

struct Parameters
{
    int sh_order;
    float point_scale;
}
ConstantBuffer<Parameters> parameters;

[shader("vertex")]
VertexOutput vertex(VertexInput input)
{
    VertexOutput output;
    output.position = mul(camera.projection, mul(camera.view, float4(input.position, 1.f)));
    output.location = input.position;
    output.sh = input.sh;
    float distance = length(input.position - camera.position);
    output.size = min(200, max(0.0001, parameters.point_scale / distance));
    return output;
}

struct FragmentInput
{
    float4 position     : SV_Position;
    float3 location     : LOCATION;
    float3 sh[16]        : SH;
}

[shader("fragment")]
float4 fragment(FragmentInput input) : SV_Target
{
    float3 direction = normalize(input.location - camera.position);
    return float4(color_from_sh(parameters.sh_order, direction, input.sh), 1.f);
}