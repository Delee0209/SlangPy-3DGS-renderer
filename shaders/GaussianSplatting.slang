import SphericalHarmonic;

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
    return covariance;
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
        return output;
    }

    float3x3 covariance = project_covariance(center, covariance_matrix(gaussian.scale, gaussian.rotation));

    float a = covariance[0][0] + 0.3f,
          b = covariance[1][0],
          d = covariance[1][1] + 0.3f;
    float determinant = a * d - b * b;

    float mid = 0.5f * (a + d);
    float radius = sqrt(max(mid * mid - determinant, 0.f));
    float lam1 = max(mid + radius, 0.01f);
    float lam2 = max(mid - radius, 0.01f);
    float2 e1 = abs(b) > 0.00001f ? normalize(float2(b, lam1 - a)) : (a >= d ? float2(1.f, 0.f) : float2(0.f, 1.f));
    float2 e2 = float2(-e1.y, e1.x);

    float2 b1 = 3.f * sqrt(lam1) * e1;
    float2 b2 = 3.f * sqrt(lam2) * e2;

    float2 delta_ndc = (input.position.x * b1 + input.position.y * b2) / (camera.resolution * 0.5f);

    VertexOutput output;
    output.position = float4(ndc.xy + delta_ndc, ndc.z, 1.f);
    output.location = input.position;
    output.color = color_from_sh(parameters.sh_order, normalize(gaussian.mean - camera.position), gaussian.sh);
    output.opacity = 1.f / (1.f + exp(-gaussian.opacity));
    return output;
}

// - - - Fragment Shader - - -

struct FragmentInput
{
    float2 location     : LOCATION;
    float3 color        : COLOR;
    float opacity       : OPACITY;
}

[shader("fragment")]
float4 fragment(FragmentInput input) : SV_Target
{
    float power = -0.5f * parameters.splat_extent * parameters.splat_extent * dot(input.location, input.location);
    if (power < -9.f) discard;

    float alpha = min(0.99, input.opacity * exp(power));
    if (alpha < 0.0001f) discard;

    return float4(input.color, alpha);
}

// - - - compute kernel - - -

[shader("compute")]
[numthreads(16, 16, 1)]
void kernel(uint3 thread_id: SV_DispatchThreadID, RWTexture2D<float4> frame, uniform float4 clear_value, uniform int primitive_count)
{
    uint2 pixel = thread_id.xy;
    uint2 dimension;
    frame.GetDimensions(dimension.x, dimension.y);
    if (any(pixel >= dimension)) return;

    float2 pixel_pos = float2(pixel) + 0.5f;

    float3 color = 0.f;
    float transmittance = 1.f;

    for (int i = 0; i < primitive_count; ++i)
    {
        uint primitive_id = order[i];
        Gaussian gaussian = gaussians[primitive_id];

        float3 view_pos = mul(camera.view, float4(gaussian.mean, 1.f)).xyz;
        float4 clip = mul(camera.projection, float4(view_pos, 1.f));

        float3 s = exp(gaussian.scale);
        float r = parameters.splat_extent * max(s.x, max(s.y, s.z));
        if (clip.w <= 0.f || view_pos.z + r >= -parameters.near_plane)
            continue;

        float inv_w = rcp(clip.w);
        float3 ndc = clip.xyz * inv_w;
        float2 mean = float2(
            (ndc.x * 0.5f + 0.5f) * camera.resolution.x,
            (0.5f - ndc.y * 0.5f) * camera.resolution.y
        );

        float2 delta = pixel_pos - mean;

        float3x3 cov3d = covariance_matrix(gaussian.scale, gaussian.rotation);
        float3x3 cov2d = project_covariance(view_pos, cov3d);

        float a = cov2d[0][0] + 0.3f;
        float b = cov2d[1][0];
        float d = cov2d[1][1] + 0.3f;
        float det = a * d - b * b;
        if (det <= 0.f) continue;

        float3 conic = float3(d, b, a) / det;
        float power = -0.5f * (conic.x * delta.x * delta.x +
                               2.f * conic.y * delta.x * delta.y +
                               conic.z * delta.y * delta.y);
        if (power < -9.f) continue;

        float opacity = rcp(1.f + exp(-gaussian.opacity));
        float alpha = min(0.99f, opacity * exp(power));
        if (alpha < 0.001f) continue;

        float3 view_dir = normalize(gaussian.mean - camera.position);
        float3 splat_color = color_from_sh(parameters.sh_order, view_dir, gaussian.sh);

        color += transmittance * alpha * splat_color;
        transmittance *= (1.f - alpha);

        if (transmittance < 0.001f) break;
    }

    color += transmittance * clear_value.xyz;
    frame[pixel] = float4(color, 1.f);
}