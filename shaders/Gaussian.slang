import Camera;

struct Gaussian
{
    float3 mean;
    float3 scale;
    float4 rotation;
    float opacity;
    float3 sh[16];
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

float3x3 project_covariance(in Camera camera, in float3 center, in float3x3 covariance)
{
    float2 focal = float2(camera.projection[0][0] * camera.resolution.x * 0.5f,
                          camera.projection[1][1] * camera.resolution.y * 0.5f);
    float3x3 jacobian = float3x3(focal.x / center.z, 0.f, -focal.x * center.x / (center.z * center.z),
                                 0.f, focal.y / center.z, -focal.y * center.y / (center.z * center.z),
                                 0.f, 0.f, 0.f);
    float3x3 transform = mul(jacobian, (float3x3)camera.view);
    return mul(mul(transform, covariance), transpose(transform));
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