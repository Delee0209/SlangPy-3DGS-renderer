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

bool is_visible(float3 position)
{
    float4 view = mul(camera.view, float4(position, 1.f));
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

    if (is_visible(gaussian.mean))
    {
        uint dst;
        InterlockedAdd(arg[0].instance_count, 1, dst); // updating instance_count

        order[dst] = gaussian_id;
    }
}