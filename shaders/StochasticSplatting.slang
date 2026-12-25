import SphericalHarmonic;
import Common;

// - - - Global Buffers - - - 

struct Gaussian
{
    float3 mean;
    float3 scale;
    float4 rotation;
    float opacity;
    float3 sh[16];
}
StructuredBuffer<Gaussian> gaussians;

StructuredBuffer<int> order;

struct Camera
{
    float3 position;
    float4x4 view;
    float4x4 projection;
    float2 resolution;
    int frame_number;
}
ConstantBuffer<Camera> camera;

struct Parameters
{
    int sh_order;
    float splat_extent;
    float near_plane;
}
ConstantBuffer<Parameters> parameters;

// - - - Vertex Shader - - -

struct VertexInput
{
    float2 position     : POSITION;
    uint instance_id    : SV_InstanceID;
}

struct VertexOutput
{
    float4 position     : SV_Position;
    float2 location     : LOCATION;
    float3 color        : COLOR;
    float opacity       : OPACITY;
    uint instance_id    : ID;
}

float3x3 quaternion_matrix(in float4 rotation)
{
    float4 q = normalize(rotation);
    float w = q.x, x = q.y, y = q.z, z = q.w;
    return float3x3(1.0 - 2.0 * y * y - 2.0 * z * z,
                    2.0 * x * y - 2.0 * w * z,
                    2.0 * x * z + 2.0 * w * y,
                    2.0 * x * y + 2.0 * w * z,
                    1.0 - 2.0 * x * x - 2.0 * z * z,
                    2.0 * y * z - 2.0 * w * x,
                    2.0 * x * z - 2.0 * w * y,
                    2.0 * y * z + 2.0 * w * x,
                    1.0 - 2.0 * x * x - 2.0 * y * y);
}

float3x3 scale_matrix(in float3 scale)
{
    float3 sigma = exp(scale);
    return float3x3(sigma.x, 0.f, 0.f,
                    0.f, sigma.y, 0.f,
                    0.f, 0.f, sigma.z);
}

float3x3 covariance_matrix(in float3 scale, in float4 rotation)
{
    float3x3 rs = mul(quaternion_matrix(rotation), scale_matrix(scale));
    float3x3 covariance = mul(rs, transpose(rs));

    return covariance; // skip filp operation here (added when needed)
}

float3x3 project_covariance(in float3 center, in float3x3 covariance)
{
    float2 focal = float2(camera.projection[0][0] * camera.resolution.x * 0.5f,
                          camera.projection[1][1] * camera.resolution.y * 0.5f);
    float3x3 jacobian = float3x3(focal.x / center.z, 0.f, -focal.x * center.x / (center.z * center.z),
                                 0.f, focal.y / center.z, -focal.y * center.y / (center.z * center.z),
                                 0.f, 0.f, 0.f);
    float3x3 transform = mul(jacobian, (float3x3)camera.view);
    return mul(mul(transform, covariance), transpose(transform));
}

float plane_depth(in float2 ndc, in float3 mean, in float3 center, in float3x3 covariance, in float mean_depth)
{
    // temporary fix for the unstable covariance - needle artifacts
    covariance = regularized(covariance, 1e-4f);
    // calculate plane normal
    float3 plane_normal = normalize(mul(camera.view, float4(mul(inverse(covariance), mean - camera.position), 0.f)).xyz);
    // constructing ray from ndc coordinate
    float4 dir = mul(inverse(camera.projection), float4(ndc, 0.5f, 1.f));
    float3 ray = normalize(dir.xyz / dir.w);
    // calculate intersection point
    float denominator = dot(plane_normal, ray);
    if (abs(denominator) < 1e-4f) return mean_depth;
    float t = dot(plane_normal, center) / denominator;
    float3 intersection = ray * t;
    if (t <= 0) return mean_depth;
    // project intersection back to ndc
    float4 clip = mul(camera.projection, float4(intersection, 1.f));
    // return depth
    return clip.z / clip.w;
}

[shader("vertex")]
VertexOutput vertex(VertexInput input)
{
    int primitive_id = (int)order[input.instance_id];
    Gaussian gaussian = gaussians[primitive_id];
    float4 clip = mul(camera.projection, mul(camera.view, float4(gaussian.mean, 1.f)));
    float3 center = mul(camera.view, float4(gaussian.mean, 1.f)).xyz;
    float3 ndc = clip.xyz / clip.w;

    float3 s = exp(gaussian.scale);
    float r = parameters.splat_extent * max(s.x, max(s.y, s.z));

    bool behind_camera = clip.w <= 0.f;
    bool intersects_near_plane = center.z + r >= -parameters.near_plane;

    if (behind_camera || intersects_near_plane)
    {
        VertexOutput output;
        output.position = float4(2.f, 2.f, 2.f, 1.f);
        output.location = input.position;
        output.color = float3(0.f);
        output.opacity = 0.f;
        output.instance_id = 0;
        return output;
    }

    float3x3 covariance = covariance_matrix(gaussian.scale, gaussian.rotation);
    float3x3 projected_covariance = project_covariance(center, covariance);

    float a = projected_covariance[0][0] + 0.3f,
          b = projected_covariance[1][0],
          d = projected_covariance[1][1] + 0.3f;

    float determinant = a * d - b * b;
    float mid = 0.5f * (a + d);
    float radius = sqrt(max(mid * mid - determinant, 0.f));
    float lam1 = max(mid + radius, 0.01f);
    float lam2 = max(mid - radius, 0.01f);
    float2 e1 = abs(b) > 0.00001f ? normalize(float2(b, lam1 - a)) : (a >= d ? float2(1.f, 0.f) : float2(0.f, 1.f));
    float2 e2 = float2(-e1.y, e1.x);

    float2 b1 = 3.f * sqrt(lam1) * e1;
    float2 b2 = 3.f * sqrt(lam2) * e2;

    float2 output_ndc = ndc.xy + (input.position.x * b1 + input.position.y * b2) / (camera.resolution * 0.5f);

    VertexOutput output;
    output.position = float4(output_ndc, plane_depth(output_ndc, gaussian.mean, center, covariance, ndc.z), 1.f);
    output.location = input.position;
    output.color = color_from_sh(parameters.sh_order, normalize(gaussian.mean - camera.position), gaussian.sh);
    output.opacity = 1.f / (1.f + exp(-gaussian.opacity));
    output.instance_id = input.instance_id;
    return output;
}

// - - - Fragment Shader - - -

struct FragmentInput
{
    float4 position     : SV_Position;
    float2 location     : LOCATION;
    float3 color        : COLOR;
    float opacity       : OPACITY;
    uint instance_id    : ID;
}

[shader("fragment")]
float4 fragment(FragmentInput input) : SV_Target
{
    float power = -0.5f * parameters.splat_extent * parameters.splat_extent * dot(input.location, input.location);
    if (power < -9.f) discard;

    float alpha = min(1.f, input.opacity * exp(power));
    if (alpha < 0.0001f) discard;

    uint2 pixel = (uint2)input.position.xy;
    RNG rng = RNG(pixel, camera.frame_number, input.instance_id);
    if (rng.sample_1d() >= alpha)
    {
        discard;
    }
    return float4(input.color, 1.f);
}