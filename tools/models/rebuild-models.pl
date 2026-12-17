#!/usr/bin/env perl
# rebuild-models.pl -- rebuilds the files the server serves under MODELS_DIR from their sources, into a staging directory.
# It never writes MODELS_DIR: `compare` checks each built file against the one there; moving files in is left to the user.
#
#   perl tools/models/rebuild-models.pl [--models DIR] [--stage DIR] [--only NAME]... [--dry-run] [--sha] COMMAND
#
#   list     the manifest: each file, its source, and what MODELS_DIR has under its name
#   fetch    download what the sources need into STAGE (resumable; size checked, and SHA-256 where the hub gives one)
#   build    make each file in STAGE/out: a tower by rocm-convert --mmproj, a checkpoint by rocm-convert, a local file by copy
#   compare  each built file against MODELS_DIR: size (and SHA-256 with --sha); a tower also by tests/mmproj_verify.py
#
# Sources: hf-file (one file of a Hugging Face repository); tower (the vision tensors of a repository, read by byte range from
# its shards, as the Python fetch_vision.py that this replaces did, then rocm-convert --mmproj); convert (a repository's checkpoint, then
# rocm-convert [opts] DIR OUT [TYPE]); local (a file on this machine); check (a path that must exist, e.g. in the ComfyUI tree);
# dir (a directory: listed only); none (the source is not recorded: listed only). A gated repository (401 or 403 from the hub)
# is reported as gated and left out. The manifest records each file's source; an unrecorded source stays `none`, never guessed.
#
# Needs: Perl core modules, curl, df, python3 (for the tower check). The GGUF writer is rocm-convert (perl/ROCm-Inference).

use strict;
use warnings;
use FindBin qw($Bin);
use File::Basename qw(dirname);
use File::Path qw(make_path);
use File::Copy qw(copy);
use Getopt::Long qw(GetOptionsFromArray);
use Digest::SHA;
use JSON::PP;

$| = 1;

my $REPO = "$Bin/../..";
my $RI   = "$REPO/perl/ROCm-Inference";
my $HF   = 'https://huggingface.co';
my @NET  = ('--connect-timeout', '30', '--retry', '3', '--retry-delay', '5');

my $MODELS = '/models';
my $STAGE  = '/data/models-rebuild';
my ($DRY, $SHA) = (0, 0);
my @ONLY;
my $PROBLEMS = 0;

# The record. name: the file in MODELS_DIR. "verified": the file here has the repository's SHA-256 (2026-12-17).
my @MANIFEST = (
    # chat GGUFs
    { name => 'Qwen3-0.6B-Q8_0.gguf', src => 'hf-file', repo => 'unsloth/Qwen3-0.6B-GGUF', path => 'Qwen3-0.6B-Q8_0.gguf',
      note => 'verified: SHA-256 equal to the repository file' },
    { name => 'Qwen3.5-0.8B-UD-Q8_K_XL.gguf', src => 'hf-file', repo => 'unsloth/Qwen3.5-0.8B-GGUF',
      path => 'Qwen3.5-0.8B-UD-Q8_K_XL.gguf', note => 'verified: SHA-256 equal to the repository file' },
    { name => 'Qwen3.5-4B-ROCMFP4.gguf', src => 'none', note => 'base Qwen/Qwen3.5-4B (GGUF metadata); the recipe is not recorded' },
    { name => 'Qwen3.6-35B-A3B-ROCMFP4.gguf', src => 'none',
      note => 'base Qwen/Qwen3.6-35B-A3B (GGUF metadata); the recipe is not recorded' },
    { name => 'Qwen3.8-27B-Q4_0_ROCMFP4_FAST.gguf', src => 'none', note => 'base Qwen/Qwen3.8-27B; the recipe is not recorded' },
    { name => 'Qwen3.8-Flash-Next-Q4_0_ROCMFP4_FAST-PLE_Q8_0.gguf', src => 'none',
      note => 'base Qwen/Qwen3.8-Flash-Next; the recipe is not recorded' },
    { name => 'gemma-4-26B-A4B-it-Q4_0_ROCMFP4.gguf', src => 'none',
      note => 'base google/gemma-4-26B-A4B (GGUF metadata); the recipe is not recorded' },
    { name => 'embeddinggemma-300M-Q8_0.gguf', src => 'none',
      note => 'not ggml-org/embeddinggemma-300M-GGUF (size and SHA-256 differ); the source is not recorded' },
    { name => 'qwen4-35b-a3b.gguf', src => 'none', note => 'source not recorded' },

    # vision towers: rocm-convert --mmproj of the repository's model.visual tensors
    { name => 'Qwen3.5-0.8B-UD-Q8_K_XL.mmproj.gguf', src => 'local', from => '/data/vision-ref/q35-0.8b-mmproj.gguf',
      note => 'a copy of the vision reference' },
    { name => 'Qwen3.5-4B-ROCMFP4.mmproj.gguf', src => 'tower', repo => 'Qwen/Qwen3.5-4B-Base' },
    { name => 'Qwen3.6-35B-A3B-ROCMFP4.mmproj.gguf', src => 'tower', repo => 'Qwen/Qwen3.6-35B-A3B' },
    { name => 'Qwen3.8-27B-Q4_0_ROCMFP4_FAST.mmproj.gguf', src => 'tower', repo => 'Qwen/Qwen3.8-27B' },
    { name => 'Qwen3.8-Flash-Next-Q4_0_ROCMFP4_FAST-PLE_Q8_0.mmproj.gguf', src => 'tower', repo => 'Qwen/Qwen3.8-Flash-Next' },
    { name => 'qwen4-35b-a3b.mmproj.gguf', src => 'none',
      note => 'the same size as Qwen3.6-35B-A3B-ROCMFP4.mmproj.gguf; the source is not recorded' },

    # speech
    { name => 'qwen3tts-talker.gguf', src => 'none', note => 'BF16 talker; the source is not recorded' },
    { name => 'qwen3tts-codec.gguf', src => 'none',
      note => 'rocm-convert of the 0.6B Base checkpoint and its speech tokenizer (PLAN item 21); not recorded' },
    { name => 'whisper-tiny.gguf', src => 'none', note => 'source not recorded' },
    { name => 'voices', src => 'dir', note => 'speech voices; not built' },

    # image and 3D: directories, listed only
    { name => 'trellis2', src => 'dir', note => 'TRELLIS.2-4B (PLAN item 21); not built' },
    { name => 'audioldm2', src => 'dir', note => 'not built' },
    { name => 'flux2-klein-4b', src => 'dir', note => 'the transformer; candidate black-forest-labs/FLUX.2-klein-4B; not built' },
    { name => 'FLUX.2-klein-9b', src => 'dir', note => 'candidate black-forest-labs/FLUX.2-klein-9B; not built' },
    { name => 'FLUX.2-klein-9b-nvfp4', src => 'dir', note => 'the user downloads (2026-12-03); not built' },
    { name => 'Qwen3-8B', src => 'dir', note => 'candidate Qwen/Qwen3-8B; not built' },
    { name => 'Mistral-Small-3.1', src => 'dir', note => 'not built' },
    { name => 'minimax-h3', src => 'dir', note => 'the four GGUFs serving uses (remade from /hf/MiniMax-H3-Image); not built' },
    { name => 'qwen-image-1', src => 'dir', note => 'not built' },
    { name => 'expander-prompts', src => 'dir', note => 'not built' },
    { name => 'nemotron-asr', src => 'dir', note => 'not built' },
    { name => 'combined-test', src => 'dir', note => 'not to recreate (hard links and duplicates; PLAN item 21)' },

    # the ComfyUI tree: checked, not fetched
    { name => 'flux2-dev-fp8 (ComfyUI)', src => 'check', from => '/comfyui/diffusion_models/flux2_dev_fp8mixed.safetensors' },
    { name => 'flux2-text-encoder (ComfyUI)', src => 'check', from => '/comfyui/text_encoders/mistral_3_small_flux2_bf16.safetensors' },
    { name => 'flux2-vae (ComfyUI)', src => 'check', from => '/comfyui/vae/flux2-vae.safetensors' },
);

# ---------------------------------------------------------------- helpers

sub say_err { print STDERR "rebuild-models: @_\n" }

sub report {
    my ($e, $status) = @_;
    $PROBLEMS++ if $status =~ /^(?:failed|DIFF)/;
    print "[$status] $e->{name}\n";
}

sub selected {
    return @MANIFEST unless @ONLY;
    my %want = map { $_ => 1 } @ONLY;
    my @sel = grep { $want{ $_->{name} } } @MANIFEST;
    my %have = map { $_->{name} => 1 } @sel;
    say_err("no manifest entry named $_") for grep { !$have{$_} } @ONLY;
    return @sel;
}

# the stdout of a command (undef when it cannot start), and its wait status
sub capture {
    my @cmd = @_;
    open my $fh, '-|', @cmd or return (undef, -1);
    binmode $fh;
    local $/;
    my $out = <$fh>;
    close $fh;
    return ($out, $?);
}

sub fsize { my ($p) = @_; return -f $p ? ((-s $p) || 0) : 0 }

sub sha256_of {
    my $sha = Digest::SHA->new(256);
    $sha->addfile($_[0], 'b');
    return $sha->hexdigest;
}

sub json_load {
    open my $fh, '<', $_[0] or die "cannot read $_[0]: $!\n";
    local $/;
    my $text = <$fh>;
    return JSON::PP->new->decode($text);
}

# free bytes on the file system holding DIR (undef when df cannot tell)
sub free_bytes {
    my ($dir) = @_;
    make_path($dir);
    my ($out, $st) = capture('df', '-P', '-B1', $dir);
    return undef if $st != 0 || !defined $out;
    my @l = split /\n/, $out;
    my @f = split ' ', ($l[-1] // '');
    return $f[3];
}

sub hf_url { my ($repo, $path) = @_; return "$HF/$repo/resolve/main/$path" }

sub out_path { my ($e) = @_; return "$STAGE/out/$e->{name}" }

sub tower_dir {
    my ($e) = @_;
    (my $base = $e->{name}) =~ s/\.gguf\z//;
    return "$STAGE/towers/$base";
}

sub checkpoint_dir {
    my ($e) = @_;
    return "$STAGE/checkpoints/" . ($e->{repo} =~ s{/}{__}gr);
}

# the files of a repository's tree: path, size, and SHA-256 for an LFS file; 'gated' on 401 or 403
sub hf_tree {
    my ($repo) = @_;
    my ($out, $st) = capture('curl', '-sSL', @NET, '-w', "\n%{http_code}", "$HF/api/models/$repo/tree/main?recursive=1");
    die "$repo: the tree request failed (curl status $st)\n" if $st != 0 || !defined $out;
    my ($code) = $out =~ /\n(\d{3})\z/;
    $out =~ s/\n\d{3}\z//;
    return 'gated' if defined $code && ($code == 401 || $code == 403);
    die "$repo: the tree is HTTP " . ($code // '?') . "\n" if !defined $code || $code != 200;
    my $list = JSON::PP->new->decode($out);
    die "$repo: 1000 entries; a paginated tree is not handled\n" if @$list >= 1000;
    return [ map { +{ path => $_->{path}, size => $_->{size}, sha256 => ($_->{lfs} ? $_->{lfs}{oid} : undef) } }
             grep { $_->{type} eq 'file' } @$list ];
}

my %TREE;
sub tree_of { my ($repo) = @_; $TREE{$repo} //= hf_tree($repo); return $TREE{$repo} }

# one GET to OUT (the progress meter on stderr), resumed from OUT when RESUME. Returns the HTTP status.
sub http_get {
    my (%o) = @_;
    my @c = ('curl', '-SL', @NET, '-w', '%{http_code}', '-o', $o{out});
    push @c, $o{progress} ? '--progress-bar' : '-s';
    push @c, '-C', '-' if $o{resume};
    push @c, $o{url};
    my ($out, $st) = capture(@c);
    return 0 if $st != 0 || !defined $out;
    my ($code) = $out =~ /(\d{3})\z/;
    return $code // 0;
}

# the bytes FROM..TO of a URL (both included), in memory; undef unless the server gives exactly that many
sub range_bytes {
    my ($url, $from, $to) = @_;
    my ($out, $st) = capture('curl', '-sSLf', @NET, '-r', "$from-$to", $url);
    return undef if $st != 0 || !defined $out;
    return length($out) == $to - $from + 1 ? $out : undef;
}

# a safetensors file's header (without __metadata__) and the offset its data starts at, read by byte ranges
sub read_header {
    my ($url) = @_;
    my $n_raw = range_bytes($url, 0, 7) or return;
    my $n = unpack('Q<', $n_raw);
    return if $n <= 0 || $n > 100_000_000;
    my $h_raw = range_bytes($url, 8, 8 + $n - 1) or return;
    my $hdr = eval { JSON::PP->new->decode($h_raw) } or return;
    delete $hdr->{__metadata__};
    return ($hdr, 8 + $n);
}

# A repository file into DEST, resumed from DEST.part and checked: its size, and its SHA-256 when the hub gives one.
# Returns 'ok', or why not.
sub fetch_file {
    my (%f) = @_;
    my ($dest, $size, $sha) = @f{qw(dest size sha256)};
    if (-f $dest && fsize($dest) == $size) {
        return 'ok' if !defined $sha || sha256_of($dest) eq $sha;
        say_err("$dest: SHA-256 differs from the hub's; fetching it again");
        unlink $dest;
    }
    my $part = "$dest.part";
    unlink $part if -f $part && fsize($part) > $size;
    make_path(dirname($dest));
    my $have = fsize($part);
    if ($have < $size) {
        my $code = http_get(out => $part, url => hf_url($f{repo}, $f{path}), resume => $have > 0, progress => $size > 10_000_000);
        return 'gated' if $code == 401 || $code == 403;
        return "failed: HTTP $code for $f{repo}/$f{path}" unless $code == 200 || $code == 206;
    }
    my $got = fsize($part);
    return "failed: $part has $got bytes, the hub says $size" if $got != $size;
    if (defined $sha) {
        my $h = sha256_of($part);
        if ($h ne $sha) {
            unlink $part;
            return "failed: $f{repo}/$f{path} SHA-256 $h, the hub's $sha (the part is removed)";
        }
    }
    rename $part, $dest or return "failed: rename $part: $!";
    return 'ok';
}

# The vision tower of a repository, as the removed fetch_vision.py made it: config.json and preprocessor_config.json, then the
# model.visual.* tensors read from the shards by byte range into DIR/vision.safetensors, and DIR's index mapping them to it.
sub make_tower_dir {
    my ($repo, $dir) = @_;
    return 'ok (already fetched)' if -f "$dir/vision.safetensors" && -f "$dir/model.safetensors.index.json";
    my $tree = tree_of($repo);
    return 'gated' unless ref $tree;
    my %by_path = map { $_->{path} => $_ } @$tree;
    make_path($dir);
    for my $f (qw(config.json preprocessor_config.json)) {
        my $e = $by_path{$f} or return "failed: $repo has no $f";
        my $r = fetch_file(repo => $repo, path => $f, dest => "$dir/$f", size => $e->{size}, sha256 => $e->{sha256});
        return $r unless $r eq 'ok';
    }
    # the shards that hold the visual tensors: the index's weight_map, or the one model.safetensors
    my %in_shard;
    if (my $ix = $by_path{'model.safetensors.index.json'}) {
        my $r = fetch_file(repo => $repo, path => 'model.safetensors.index.json', dest => "$dir/source-index.json",
                           size => $ix->{size}, sha256 => $ix->{sha256});
        return $r unless $r eq 'ok';
        my $wm = json_load("$dir/source-index.json")->{weight_map};
        return "failed: $repo: its index has no weight_map" unless $wm;
        for my $t (sort keys %$wm) {
            push @{ $in_shard{ $wm->{$t} } }, $t if $t =~ /^model\.visual\./;
        }
    } elsif ($by_path{'model.safetensors'}) {
        my ($hdr) = read_header(hf_url($repo, 'model.safetensors'));
        return "failed: $repo: model.safetensors has no readable header" unless $hdr;
        push @{ $in_shard{'model.safetensors'} }, grep { /^model\.visual\./ } sort keys %$hdr;
    } else {
        return "failed: $repo has no safetensors index and no model.safetensors";
    }
    my $n_visual = 0;
    $n_visual += @{ $in_shard{$_} } for keys %in_shard;
    return "failed: $repo has no model.visual.* tensors" unless $n_visual;

    my (%new_hdr, @data);
    my $off = 0;
    for my $shard (sort keys %in_shard) {
        my $url = hf_url($repo, $shard);
        my ($hdr, $base) = read_header($url);
        return "failed: $shard: no readable header" unless $hdr;
        my @names = sort @{ $in_shard{$shard} };
        my ($lo, $hi, $sum) = (-1, -1, 0);
        for my $k (@names) {
            my $h = $hdr->{$k} or return "failed: $shard has no $k";
            my ($a, $b) = @{ $h->{data_offsets} };
            $lo = $a if $lo < 0 || $a < $lo;
            $hi = $b if $b > $hi;
            $sum += $b - $a;
        }
        # one range when the visual tensors are one block of the shard (usual); else a range each
        my $contig = $hi - $lo <= 1.1 * $sum;
        my $block;
        if ($contig) {
            $block = range_bytes($url, $base + $lo, $base + $hi - 1);
            return "failed: $shard: the visual block" unless defined $block;
        }
        for my $k (@names) {
            my ($a, $b) = @{ $hdr->{$k}{data_offsets} };
            my $bytes = $contig ? substr($block, $a - $lo, $b - $a) : range_bytes($url, $base + $a, $base + $b - 1);
            return "failed: $shard: $k" unless defined $bytes && length($bytes) == $b - $a;
            $new_hdr{$k} = { dtype => $hdr->{$k}{dtype}, shape => $hdr->{$k}{shape}, data_offsets => [ $off, $off + $b - $a ] };
            push @data, $bytes;
            $off += $b - $a;
        }
        printf "  %s: %d tensors, %.2f GB so far\n", $shard, scalar(@names), $off / 1e9;
    }

    my $hb = JSON::PP->new->canonical->encode(\%new_hdr);
    $hb .= ' ' x ((8 - length($hb) % 8) % 8);
    my $vis = "$dir/vision.safetensors";
    open my $vo, '>', "$vis.part" or return "failed: cannot write $vis.part: $!";
    binmode $vo;
    print {$vo} pack('Q<', length $hb), $hb, @data or return "failed: writing $vis.part";
    close $vo or return "failed: closing $vis.part";
    rename "$vis.part", $vis or return "failed: rename $vis";

    my $index = { metadata => {}, weight_map => { map { $_ => 'vision.safetensors' } keys %new_hdr } };
    my $ixp = "$dir/model.safetensors.index.json";
    open my $io, '>', $ixp or return "failed: cannot write $ixp: $!";
    print {$io} JSON::PP->new->canonical->encode($index) or return "failed: writing $ixp";
    close $io or return "failed: closing $ixp";
    return 'ok';
}

# rocm-convert with the module paths it needs; its output is on this process's stdout
sub rocm_convert {
    my @args = @_;
    my $st = system('perl', "-I$RI/lib", "-I$RI/blib/lib", "-I$RI/blib/arch", "$RI/bin/rocm-convert", @args);
    return $st == 0;
}

# ---------------------------------------------------------------- the commands

sub cmd_list {
    printf "%-60s %-8s %-46s %s\n", 'name', 'source', 'from', "in $MODELS";
    for my $e (selected()) {
        my $from = $e->{repo} // $e->{from} // '-';
        my $here;
        if ($e->{src} eq 'check') {
            $here = -e $e->{from} ? 'present' : 'absent';
        } else {
            my $p = "$MODELS/$e->{name}";
            $here = -d $p ? 'dir' : -f $p ? sprintf('%d bytes', fsize($p)) : 'absent';
        }
        printf "%-60s %-8s %-46s %s\n", $e->{name}, $e->{src}, $from, $here;
        print "    $e->{note}\n" if $e->{note};
    }
    return 0;
}

sub fetch_entry {
    my ($e) = @_;
    if ($e->{src} eq 'hf-file') {
        my $tree = tree_of($e->{repo});
        return 'gated' unless ref $tree;
        my ($f) = grep { $_->{path} eq $e->{path} } @$tree;
        return "failed: $e->{repo} has no $e->{path}" unless $f;
        return fetch_file(repo => $e->{repo}, path => $f->{path}, dest => out_path($e), size => $f->{size}, sha256 => $f->{sha256});
    }
    if ($e->{src} eq 'tower') {
        return make_tower_dir($e->{repo}, tower_dir($e));
    }
    # convert: the checkpoint's top-level weights, configs and tokenizer files
    my $tree = tree_of($e->{repo});
    return 'gated' unless ref $tree;
    my $dir = checkpoint_dir($e);
    my @want = grep { $_->{path} !~ m{/} && $_->{path} =~ /\.(?:safetensors|json|jinja|model|txt)\z/ } @$tree;
    my $need = 0;
    for my $f (@want) {
        my $have = fsize("$dir/$f->{path}");
        $need += $f->{size} - $have if $have < $f->{size};
    }
    my $free = free_bytes($STAGE);
    return sprintf('failed: %.1f GB to fetch, %.1f GB free in %s', $need / 1e9, $free / 1e9, $STAGE)
        if defined $free && $free < $need;
    for my $f (@want) {
        my $r = fetch_file(repo => $e->{repo}, path => $f->{path}, dest => "$dir/$f->{path}", size => $f->{size}, sha256 => $f->{sha256});
        return $r unless $r eq 'ok';
    }
    return 'ok';
}

sub cmd_fetch {
    for my $e (selected()) {
        next unless $e->{src} =~ /^(?:hf-file|tower|convert)$/;
        if ($DRY) { print "[dry-run] fetch $e->{name} from " . ($e->{repo} // '?') . "\n"; next }
        my $r = eval { fetch_entry($e) };
        $r = 'failed: ' . ($@ =~ s/\n+\z//r) unless defined $r;
        report($e, $r);
    }
    return 0;
}

sub build_entry {
    my ($e) = @_;
    my $out = out_path($e);
    make_path(dirname($out));
    if ($e->{src} eq 'hf-file') {
        return -f $out ? 'ok (fetched)' : 'not fetched (run fetch)';
    }
    if ($e->{src} eq 'local') {
        return "failed: $e->{from} is missing" unless -f $e->{from};
        return 'ok (already built)' if -f $out;
        copy($e->{from}, "$out.part") or return "failed: copy: $!";
        rename "$out.part", $out or return "failed: rename $out.part: $!";
        return 'ok';
    }
    return 'ok (already built; remove it to rebuild)' if -f $out;
    if ($e->{src} eq 'tower') {
        my $dir = tower_dir($e);
        return 'not fetched (run fetch)' unless -f "$dir/vision.safetensors";
        return rocm_convert('--mmproj', $dir, $out) ? 'ok' : 'failed: rocm-convert --mmproj';
    }
    if ($e->{src} eq 'convert') {
        my $dir = checkpoint_dir($e);
        return 'not fetched (run fetch)' unless -f "$dir/config.json";
        my @args = (@{ $e->{opts} // [] }, $dir, $out);
        push @args, $e->{type} if defined $e->{type};
        return rocm_convert(@args) ? 'ok' : 'failed: rocm-convert';
    }
    return 'skipped';
}

sub cmd_build {
    for my $e (selected()) {
        next unless $e->{src} =~ /^(?:local|hf-file|tower|convert)$/;
        if ($DRY) { print "[dry-run] build $e->{name}\n"; next }
        my $r = eval { build_entry($e) };
        $r = 'failed: ' . ($@ =~ s/\n+\z//r) unless defined $r;
        report($e, $r);
    }
    return 0;
}

sub cmd_compare {
    for my $e (selected()) {
        next unless $e->{src} =~ /^(?:local|hf-file|tower|convert)$/;
        my $out = out_path($e);
        my $here = "$MODELS/$e->{name}";
        if (!-f $out) { report($e, 'not built'); next }
        my @notes;
        if ($e->{src} eq 'tower') {
            my ($res, $st) = capture('python3', '-P', "$REPO/tests/mmproj_verify.py", tower_dir($e), $out);
            if ($st != 0) { report($e, 'DIFF: tests/mmproj_verify.py failed' . ($res ? ": $res" : '')); next }
            push @notes, 'mmproj_verify passed';
        }
        if (!-f $here) { report($e, join('; ', 'new (absent in MODELS_DIR)', @notes)); next }
        if (fsize($out) != fsize($here)) {
            report($e, sprintf('DIFF size: built %d, MODELS_DIR %d', fsize($out), fsize($here)));
            next;
        }
        push @notes, 'size equal';
        if ($SHA) {
            if (sha256_of($out) ne sha256_of($here)) { report($e, 'DIFF SHA-256 (same size)'); next }
            push @notes, 'SHA-256 equal';
        }
        report($e, 'ok (' . join(', ', @notes) . ')');
    }
    return 0;
}

sub usage {
    say_err('usage: rebuild-models.pl [--models DIR] [--stage DIR] [--only NAME]... [--dry-run] [--sha] list|fetch|build|compare');
    return 2;
}

sub main {
    my @args = @_;
    GetOptionsFromArray(\@args, 'models=s' => \$MODELS, 'stage=s' => \$STAGE, 'only=s' => \@ONLY,
                        'dry-run' => \$DRY, 'sha' => \$SHA) or return usage();
    my %run = (list => \&cmd_list, fetch => \&cmd_fetch, build => \&cmd_build, compare => \&cmd_compare);
    my $cmd = shift @args;
    return usage() unless defined $cmd && $run{$cmd} && !@args;
    my $rc = $run{$cmd}->();
    return $PROBLEMS ? 1 : $rc;
}

exit main(@ARGV);
