static const float PI = 3.14159265358979323846;

// precomputed SH normalization constant
static const float SH_C0 = 0.28209479177387814f;
static const float SH_C1 = 0.4886025119029199f;
static const float SH_C2[5] = {1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f, -1.0925484305920792f, 0.5462742152960396f};
static const float SH_C3[7] = {-0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f, 0.3731763325901154f, -0.4570457994644658f, 1.445305721320277f, -0.5900435899266435f};

// helper functions to extract rgb color from SH coefficient
float3 color_from_sh(in int degree, in float3 direction, in float3 sh[16])
{
    float3 color = float3(0.5f);
    color += SH_C0 * sh[0];
    if (degree > 0)
    {
        float x = direction.x, y = direction.y, z = direction.z;
        color = color - SH_C1 * y * sh[1] +
                        SH_C1 * z * sh[2] - 
                        SH_C1 * x * sh[3];
        if (degree > 1)
        {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            color = color + SH_C2[0] * xy * sh[4] +
                            SH_C2[1] * yz * sh[5] +
                            SH_C2[2] * (2.f * zz - xx - yy) * sh[6] +
                            SH_C2[3] * xz * sh[7] +
                            SH_C2[4] * (xx - yy) * sh[8];
            if (degree > 2)
            {
                color = color + SH_C3[0] * y * (3.f * xx - yy) * sh[9] +
                                SH_C3[1] * xy * z * sh[10] +
                                SH_C3[2] * y * (4.f * zz - xx - yy) * sh[11] +
                                SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy) * sh[12] +
                                SH_C3[4] * x * (4.f * zz - xx - yy) * sh[13] +
                                SH_C3[5] * z * (xx - yy) * sh[14] +
                                SH_C3[6] * x * (xx - 3.f * yy) * sh[15];
            }
        }
    }
    return clamp(color, 0.f, 1e5f);
}