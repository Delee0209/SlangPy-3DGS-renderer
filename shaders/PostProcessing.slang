void accumulate(in float4 output, inout float4 accumulated, in int frame_number)
{
    accumulated = accumulated + (output - accumulated) / frame_number;
}