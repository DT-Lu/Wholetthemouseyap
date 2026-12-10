# Convert HDF5 recordings (e.g. saved by the recording GUI) to WAV.
#
#   julia --project=. scripts/h5_to_wav.jl --inspect file.h5            # show what is inside
#   julia --project=. scripts/h5_to_wav.jl file.h5  outdir [options]    # one file
#   julia --project=. scripts/h5_to_wav.jl in_dir/  outdir [options]    # every .h5/.hdf5 below
#
# Options (all optional; detected automatically otherwise):
#   --dataset=/group/data          audio dataset; comma-separated 1-D datasets are stacked as channels
#   --all-datasets                 convert every audio-like dataset (one WAV each)
#   --fs=300000                    sample rate in Hz (required if not stored in the file)
#   --channels=1,3                 keep only these channels (1-based)
#   --channel-dim=1|2              which dimension (as HDF5.jl reports it) indexes channels
#   --format=pcm16|pcm32|float32   default: Int16→pcm16, Int32→pcm32, otherwise float32
#   --scale=none|<number>          default auto (see H5Wav.h5_to_wav docstring)
#   --segment-s=600                split output every N seconds

include(joinpath(@__DIR__, "..", "src", "H5Wav.jl"))
using .H5Wav

function parse_cli(args)
    pos = String[]; kw = Dict{Symbol,Any}(); inspect = false
    for a in args
        if a == "--inspect"
            inspect = true
        elseif a == "--all-datasets"
            kw[:all_datasets] = true
        elseif startswith(a, "--")
            k, v = split(a[3:end], "="; limit=2)
            k = Symbol(replace(k, "-" => "_"))
            kw[k] = if k === :dataset
                occursin(",", v) ? String.(split(v, ",")) : String(v)
            elseif k in (:fs, :segment_s)
                parse(Float64, v)
            elseif k === :channels
                parse.(Int, split(v, ","))
            elseif k === :channel_dim
                parse(Int, v)
            elseif k === :format
                Symbol(v)
            elseif k === :scale
                v == "none" ? :none : v == "auto" ? :auto : parse(Float64, v)
            else
                error("unknown option --$k")
            end
        else
            push!(pos, a)
        end
    end
    return pos, kw, inspect
end

pos, kw, inspect = parse_cli(ARGS)
if inspect
    isempty(pos) && error("usage: --inspect file.h5")
    foreach(h5_tree, pos)
elseif length(pos) == 2
    src, out = pos
    if isdir(src)
        _, failed = convert_dir(src, out; kw...)
        isempty(failed) || exit(1)
    else
        h5_to_wav(src, out; kw...)
    end
else
    println(stderr, "usage: julia --project=. scripts/h5_to_wav.jl [--inspect] <file.h5|dir> [outdir] [options]")
    exit(2)
end
