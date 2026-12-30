struct Camera
{
    float3 position;
    float4x4 view;
    float4x4 projection;
    float2 resolution;
    int frame_number;
    float near_plane;
    float fov;
}