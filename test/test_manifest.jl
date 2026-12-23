@testset "manifest: scan and build" begin
    d = mktempdir()
    mk(p) = (mkpath(dirname(joinpath(d, p))); touch(joinpath(d, p)))
    foreach(mk, ("control/m1.h5", "control/m1.wav", "control/m1_bouts.jld", "control/m2.h5",
                 "treated/m1.h5", "treated/m2.jld", "treated/out/files.csv", "treated/out/atlas/bout_wav/tile_001.wav"))
    files = relpath.(scan_recordings(d), d)
    @test sort(replace.(files, '\\' => '/')) == ["control/m1.h5", "control/m2.h5", "treated/m1.h5", "treated/m2.jld"]
    rows, notes = build_manifest(d)
    @test [r.batch for r in rows] == ["control", "control", "treated", "treated"]
    @test [r.mouse_id for r in rows] == ["m1", "m2", "m1", "m2"]
    @test any(occursin("paired", n) for n in notes)
    # written file reads back with compare_batches' reader
    out = joinpath(d, "manifest.csv")
    @test write_manifest(rows, out) === nothing
    a, b, la, lb = read_batch_manifest(out)
    @test (la, lb) == ("control", "treated")
    @test [e.mouse_id for e in a] == ["m1", "m2"]
    @test isfile(a[1].path)
    # an existing manifest is kept as a backup
    saved = write_manifest(rows, out)
    @test saved !== nothing && isfile(saved)
    @test_throws ArgumentError write_manifest(rows, out; backup=false)
    # order and channel
    rows2, _ = build_manifest(d; order=["treated", "control"], channel=2)
    @test rows2[1].batch == "treated"
    @test all(r -> r.channel == "2", rows2)
    @test_throws ArgumentError build_manifest(d; order=["treated", "x"])
end

@testset "manifest: mouse IDs and errors" begin
    d = mktempdir()
    mk(p) = (mkpath(dirname(joinpath(d, p))); touch(joinpath(d, p)))
    foreach(mk, ("ctrl/A01_s1.wav", "ctrl/A02_s1.wav", "drug/A03_s1.wav", "drug/A04_s1.wav"))
    rows, notes = build_manifest(d)                       # names differ: no IDs, descriptive
    @test all(r -> isempty(r.mouse_id), rows)
    @test any(occursin("descriptive", n) for n in notes)
    rows, notes = build_manifest(d; mouse="(A\\d+)")
    @test [r.mouse_id for r in rows] == ["A01", "A02", "A03", "A04"]
    @test any(occursin("unpaired", n) for n in notes)
    @test_throws ArgumentError build_manifest(d; mouse="(B\\d+)")
    # batch from the path
    rows, _ = build_manifest(d; batch="^(ctrl|drug)/")
    @test sort(unique(r.batch for r in rows)) == ["ctrl", "drug"]
    mk("extra/x.wav")
    @test_throws ArgumentError build_manifest(d)          # three batches
    e = mktempdir(); mk2(p) = (mkpath(dirname(joinpath(e, p))); touch(joinpath(e, p)))
    mk2("loose.wav"); mk2("a/x.wav")
    @test_throws ArgumentError build_manifest(e)          # a file outside batch folders
    @test_throws ArgumentError build_manifest(mktempdir())
end
