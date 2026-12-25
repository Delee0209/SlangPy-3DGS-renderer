struct RNG
{
    uint state;

    __init(uint seed)
    {
        state = seed;
    }

    __init(uint2 pixel, uint sample_index)
    {
        state = (pixel.x * 100591) ^ (pixel.y * 102191) ^ (sample_index * 103643);
    }

    __init(uint2 pixel, uint sample_index, uint variation)
    {
        state = (pixel.x * 100591) ^ (pixel.y * 102191) ^ (sample_index * 103643) ^ (variation * 0x9e3779b9u);
    }

    [mutating]
    uint next()
    {
        const uint A = 1664525u;
        const uint C = 1013904223u;
        state = (A * state + C);
        return state;
    }

    [mutating]
    float sample_1d()
    { 
        return (next() >> 8) * 0x1p-24;
    }

    [mutating]
    float2 sample_2d()
    {
        float2 result;
        result.x = sample_1d();
        result.y = sample_1d();
        return result;
    }

    [mutating]
    float3 sample_3d()
    {
        float3 result;
        result.x = sample_1d();
        result.y = sample_1d();
        result.z = sample_1d();
        return result;
    }

    [mutating]
    float4 sample_4d()
    {
        float4 result;
        result.x = sample_1d();
        result.y = sample_1d();
        result.z = sample_1d();
        result.w = sample_1d();
        return result;
    }
}

float2x2 inverse(float2x2 m)
{
    float det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    float inv_det = 1.0 / det;
    return float2x2(m[1][1] * inv_det, -m[0][1] * inv_det,
                    -m[1][0] * inv_det, m[0][0] * inv_det);
}

float3x3 inverse(float3x3 m)
{
    float3 r0 = m[0], r1 = m[1], r2 = m[2];

    float3 c0 = cross(r1, r2);
    float3 c1 = cross(r2, r0);
    float3 c2 = cross(r0, r1);

    float inv_det = 1.0 / dot(r0, c0);
    return transpose(float3x3(c0, c1, c2)) * inv_det;
}

float4x4 inverse(float4x4 m)
{
    float3 a = m[0].xyz, b = m[1].xyz, c = m[2].xyz, d = m[3].xyz;
    float x = m[0].w, y = m[1].w, z = m[2].w, w = m[3].w;

    float3 s = cross(a, b);
    float3 t = cross(c, d);
    float3 u = a * y - b * x;
    float3 v = c * w - d * z;

    float inv_det = 1.0 / (dot(s, v) + dot(t, u));
    s *= inv_det;
    t *= inv_det;
    u *= inv_det;
    v *= inv_det;

    float3 r0 = cross(b, v) + t * y;
    float3 r1 = cross(v, a) - t * x;
    float3 r2 = cross(d, u) + s * w;
    float3 r3 = cross(u, c) - s * z;

    return transpose(float4x4(float4(r0, -dot(b, t)),
                              float4(r1, dot(a, t)),
                              float4(r2, -dot(d, s)),
                              float4(r3, dot(c, s))));
}

float3x3 regularized(in float3x3 mat, in float eps)
{
    float3x3 r = mat;
    r[0][0] += eps;
    r[1][1] += eps;
    r[2][2] += eps;
    return r;
}