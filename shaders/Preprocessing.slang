import Gaussian;
import Camera;

StructuredBuffer<Gaussian> gaussians;

RWStructuredBuffer<int> order;

ConstantBuffer<Camera> camera;

struct DrawIndexedIndirectArgs
{
    uint index_count;
    uint instance_count;
    uint first_index;
    int vertex_offset;
    uint first_instance;
}
RWStructuredBuffer<DrawIndexedIndirectArgs> arg;

uniform int primitive_count;

bool is_gaussian_visible(in Gaussian gaussian)
{
    float3 s = exp(gaussian.scale);
    float radius = 3.f * max(s.x, max(s.y, s.z));

    float4 clip = mul(camera.projection, mul(camera.view, float4(gaussian.mean, 1.f)));
    float3 center = mul(camera.view, float4(gaussian.mean, 1.f)).xyz;

    // stability culling, aggressively cull gaussian around near plane
    bool behind_camera = clip.w < 0.f;
    bool intersects_near_plane = center.z + radius >= -camera.near_plane;
    if (behind_camera || intersects_near_plane) return false;

    // construct frustum plane
    float4x4 view_projection = mul(camera.projection, camera.view);
    float4 r0 = view_projection[0];
    float4 r1 = view_projection[1];
    float4 r2 = view_projection[2];
    float4 r3 = view_projection[3];

    float4 planes[6] = { r3 + r0,
                         r3 - r0,
                         r3 + r1,
                         r3 - r1,
                         r3 + r2, // near plane - keeping -1 to 1 (doesn't matter, since the stability culling will perform the same thing)
                         r3 - r2 };

    // frustum culling
    [unroll]
    for (uint i = 0; i < 6; i ++)
    {
        float4 plane = planes[i] /= length(planes[i].xyz);
        float distance = dot(plane.xyz, gaussian.mean) + plane.w;
        if (distance < -radius) return false;
    }
    return true;
}

bool is_centroid_visible(in Gaussian gaussian)
{
    float4 view = mul(camera.view, float4(gaussian.mean, 1.f));
    float4 clip = mul(camera.projection, view);

    if (clip.w <= 0.0)
        return false;

    bool inside = abs(clip.x) <= clip.w && abs(clip.y) <= clip.w && clip.z >= 0.0 && clip.z <= clip.w;

    return inside;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void frustum_culling(uint3 thread_id: SV_DispatchThreadID)
{
    uint gaussian_id = thread_id.x;

    if (gaussian_id >= primitive_count) return;

    Gaussian gaussian = gaussians[gaussian_id];

    if (is_gaussian_visible(gaussian))
    {
        uint dst;
        InterlockedAdd(arg[0].instance_count, 1, dst); // updating instance_count
        order[dst] = gaussian_id;
    }
}