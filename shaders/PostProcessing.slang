void accumulate(in float4 output, inout float4 pixel, in int frame_number)
{
    pixel = pixel + (output - pixel) / frame_number;
}