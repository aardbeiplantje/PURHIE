use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use MIME::Base64 qw(encode_base64);
use Time::HiRes qw(sleep);

# bin/rocm-inference-server --trellis2 DIR with DIR/TRELLIS.2-Turbo (the distilled model, 4 shape steps): both models are listed (kind
# 3d) with the same parameters; an unknown model is 400 and names both; a job without "model" is trellis-2-turbo (its progress shows the
# shape SLAT (512) stage with 4 steps) and completes as a glTF; a job with "model":"trellis-2" is trellis-2 and is cancelled by DELETE.
# The directory without TRELLIS.2-Turbo lists trellis-2 alone and defaults to it; an incomplete TRELLIS.2-Turbo (empty) leaves it out
# and the server starts. With --jobs, a record written before the models (no "aux") is listed as trellis-2. The servers run one after
# the other. Needs the TRELLIS.2 files with TRELLIS.2-Turbo (ROCM_INFERENCE_TEST_TRELLIS2=DIR) and an image
# (ROCM_INFERENCE_TEST_TRELLIS2_IMAGE=PNG); the 512 jobs with texture false, a few minutes each with the model loads. The texture jobs
# (512 and 1024, texture true) are stopped once their texture flow is seen: the 1024 job runs the shape cascade first, so each takes
# several minutes; each poll is limited to 20 minutes.
my $dirt = $ENV{ROCM_INFERENCE_TEST_TRELLIS2};
my $img = $ENV{ROCM_INFERENCE_TEST_TRELLIS2_IMAGE};
plan skip_all => 'set ROCM_INFERENCE_TEST_TRELLIS2 (the --trellis2 directory) and ROCM_INFERENCE_TEST_TRELLIS2_IMAGE (a PNG) to run'
    unless $dirt && -d $dirt && $img && -f $img;
plan skip_all => "no $dirt/TRELLIS.2-Turbo (pipeline.json and ckpts/)"
    unless -f "$dirt/TRELLIS.2-Turbo/pipeline.json" && -d "$dirt/TRELLIS.2-Turbo/ckpts";
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };

my $top = tempdir(CLEANUP => 1);
my $J = JSON::PP->new->utf8->canonical;
my $SOCK;  # the socket of the server running now (start_server)

open my $fh, '<:raw', $img or die "$img: $!";
my $png = do { local $/; <$fh> };
close $fh or die "$img: $!";
my @alice = ('X-Remote-User: alice');  # the jobs are alice's (nginx's X-Remote-User)

sub http {  # (status, body); the method, the target, the data, then the request header lines
    my ($method, $target, $data, @headers) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $SOCK, Type => SOCK_STREAM) or die "connect: $!";
    my $body = defined $data ? $J->encode($data) : '';
    print $c "$method $target HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n" . join('', map { "$_\r\n" } @headers)
             . "Content-Length: " . length($body) . "\r\n\r\n$body";
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = ($head // '') =~ m{^HTTP/1\.1 (\d+)};
    return ($status, $rest // '');
}

sub start_server {  # (name, the server's arguments): its pid and pipe, once its socket listens (the caller checks it)
    my ($name, @args) = @_;
    my $files = "$top/$name-files";
    mkdir $files or die "$files: $!";
    $SOCK = "$top/$name.sock";
    my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', @args, '--listen', $SOCK,
        '--files', $files, '--nolog' or die "cannot start the server: $!";
    for (1 .. 600) { last if -S $SOCK; sleep 0.1 }
    return ($pid, $srv);
}

sub stop_server {  # by its pid: TERM, the pipe closed (which waits for the exit), then the check that it is gone
    my ($pid, $srv) = @_;
    kill TERM => $pid or diag("kill TERM $pid: $!");
    close $srv;
    ok(!kill(0, $pid), "server $pid has exited");
}

sub run_to_end {  # polls a job until it is not in progress: its last state, and the shape stages it showed (stage => steps)
    my ($id, @user) = @_;
    my ($state, %steps) = ({});
    for (1 .. 2400) {  # at most 20 minutes
        my ($st, $body) = http(GET => "/v1/3d/generations/$id", undef, @user);
        $state = eval { $J->decode($body) } // {};
        my $p = $state->{progress};
        $steps{ $p->{stage} } //= $p->{steps} if ref $p eq 'HASH' && defined $p->{stage};
        last unless ($state->{status} // '') eq 'in_progress';
        sleep 0.25;
    }
    return ($state, %steps);
}

sub link_dir {  # DEST: a directory of symlinks to the entries of $dirt, except TRELLIS.2-Turbo
    my ($dest) = @_;
    mkdir $dest or die "$dest: $!";
    opendir my $dh, $dirt or die "$dirt: $!";
    my @names = grep { !/\A\.\.?\z/ && $_ ne 'TRELLIS.2-Turbo' } readdir $dh;
    closedir $dh or die "$dirt: $!";
    for my $e (@names) { symlink("$dirt/$e", "$dest/$e") or die "symlink $dest/$e: $!" }
}

# ---- both models
my ($pid, $srv) = start_server('both', '--trellis2', $dirt);
ok(-S $SOCK, 'the server with --trellis2 DIR (both models) listens') or BAIL_OUT('no server');

my ($st, $body) = http(GET => '/v1/models?kind=3d');
my %by = map { $_->{id} => $_ } eval { @{ $J->decode($body)->{data} } };
is_deeply([sort keys %by], ['trellis-2', 'trellis-2-turbo'], 'both 3D models are listed') or diag $body;
for my $id (qw(trellis-2 trellis-2-turbo)) {
    my $m = $by{$id} // {};
    is($m->{kind}, '3d', "$id: kind 3d");
    is_deeply($m->{endpoints}, ['/v1/3d/generations'], "$id: its endpoint");
    ok($m->{description} && $m->{usage} && $m->{parameters}{image}, "$id: its purpose and usage");
}
is_deeply($by{'trellis-2-turbo'}{parameters}, $by{'trellis-2'}{parameters}, 'the two share the parameters');
like($by{'trellis-2-turbo'}{description} // '', qr/default/, 'the Turbo description says it is the default');

($st, $body) = http(POST => '/v1/3d/generations', { image => encode_base64($png, ''), model => 'trellis-9', resolution => 512 });
is($st, 400, 'an unknown model: 400') or diag $body;
like($body, qr/\Qtrellis-2 and trellis-2-turbo\E/, 'which names both models');

# no model: trellis-2-turbo; 4 shape steps; the glTF
($st, $body) = http(POST => '/v1/3d/generations', { image => encode_base64($png, ''), resolution => 512, seed => 1,
                                                    texture => JSON::PP::false }, @alice);
is($st, 200, 'a job without a model starts') or diag substr($body, 0, 300);
my $job = eval { $J->decode($body) } // {};
is($job->{model}, 'trellis-2-turbo', 'and it is trellis-2-turbo, the default');
my ($state, %steps) = run_to_end($job->{id}, @alice);
is($state->{status}, 'completed', 'the Turbo job completes') or diag $J->encode($state);
is($state->{model}, 'trellis-2-turbo', 'its state names the model');
is($steps{'shape SLAT (512)'}, 4, 'its shape SLAT (512) stage runs 4 steps') or diag join(', ', map { "$_=$steps{$_}" } sort keys %steps);
($st, $body) = http(GET => "/v1/3d/generations/$job->{id}/content", undef, @alice);
is($st, 200, 'the model downloads');
is(substr($body, 0, 4), 'glTF', 'the model is a binary glTF');

# model trellis-2: the 4B model, cancelled while it runs
($st, $body) = http(POST => '/v1/3d/generations', { image => encode_base64($png, ''), model => 'trellis-2', resolution => 512,
                                                    seed => 1, texture => JSON::PP::false }, @alice);
is($st, 200, 'a job with model trellis-2 starts') or diag substr($body, 0, 300);
$job = eval { $J->decode($body) } // {};
is($job->{model}, 'trellis-2', 'and it is trellis-2');
($st, $body) = http(DELETE => "/v1/3d/generations/$job->{id}", undef, @alice);
is($st, 200, 'its DELETE cancels it') or diag $body;
is((eval { $J->decode($body) } // {})->{model}, 'trellis-2', 'the cancel answer names trellis-2');
($state) = run_to_end($job->{id}, @alice);
is($state->{status}, 'failed', 'the cancelled job ends as failed') or diag $J->encode($state);
like($state->{error} // '', qr/cancelled/, 'with the error "cancelled"');

# the texture flow of trellis-2-turbo runs the steps of its pipeline.json: 512 its tex_slat_sampler, 1024 tex_slat_sampler_1024
# (tex_slat_sampler when that entry is absent)
open my $pjh, '<:raw', "$dirt/TRELLIS.2-Turbo/pipeline.json" or die "$dirt/TRELLIS.2-Turbo/pipeline.json: $!";
my $pjs = do { local $/; <$pjh> };
close $pjh or die "$dirt/TRELLIS.2-Turbo/pipeline.json: $!";
my $pargs = $J->decode($pjs)->{args};
my %want = (512 => $pargs->{tex_slat_sampler}{params}{steps},
            1024 => ($pargs->{tex_slat_sampler_1024} // $pargs->{tex_slat_sampler})->{params}{steps});
for my $res (512, 1024) {
    ($st, $body) = http(POST => '/v1/3d/generations', { image => encode_base64($png, ''), resolution => $res, seed => 1,
                                                        texture => JSON::PP::true }, @alice);
    is($st, 200, "a texture job at $res starts") or diag substr($body, 0, 300);
    $job = eval { $J->decode($body) } // {};
    my ($tstate, $tsteps, $seen) = ({}, undef, 0);
    for (1 .. 4800) {  # at most 20 minutes
        my ($gst, $gbody) = http(GET => "/v1/3d/generations/$job->{id}", undef, @alice);
        $tstate = eval { $J->decode($gbody) } // {};
        my $p = $tstate->{progress};
        if (ref $p eq 'HASH' && ($p->{stage} // '') eq 'texture flow') {
            ($seen, $tsteps) = (1, $p->{steps});
            last;
        }
        last unless ($tstate->{status} // '') eq 'in_progress';
        sleep 0.25;
    }
    ok($seen, "the texture flow at $res is seen") or diag 'the job ended or timed out first: ' . $J->encode($tstate);
    is($tsteps, $want{$res}, "the texture flow at $res runs the steps of pipeline.json") if $seen;
    if (($tstate->{status} // '') eq 'in_progress') {
        ($st, $body) = http(DELETE => "/v1/3d/generations/$job->{id}", undef, @alice);
        is($st, 200, "the texture job at $res is cancelled") or diag $body;
    }
    my ($end) = run_to_end($job->{id}, @alice);
    ok(($end->{status} // '') ne 'in_progress', "the texture job at $res has ended") or diag $J->encode($end);
}
stop_server($pid, $srv);

# ---- --trellis2 without TRELLIS.2-Turbo: trellis-2 alone, and the default
my $only = "$top/only-4b";
link_dir($only);
($pid, $srv) = start_server('only4b', '--trellis2', $only);
ok(-S $SOCK, 'the server without TRELLIS.2-Turbo listens') or BAIL_OUT('no server');
($st, $body) = http(GET => '/v1/models?kind=3d');
is_deeply([map { $_->{id} } eval { @{ $J->decode($body)->{data} } }], ['trellis-2'], 'only trellis-2 is listed') or diag $body;
($st, $body) = http(POST => '/v1/3d/generations', { image => encode_base64($png, ''), model => 'trellis-2-turbo', resolution => 512 });
is($st, 400, 'trellis-2-turbo is not served here: 400') or diag $body;
like($body, qr/this server has trellis-2\)/, 'which names trellis-2 as the one served');
($st, $body) = http(POST => '/v1/3d/generations', { image => encode_base64($png, ''), resolution => 512, texture => JSON::PP::false },
                    @alice);
is($st, 200, 'a job without a model starts') or diag substr($body, 0, 300);
$job = eval { $J->decode($body) } // {};
is($job->{model}, 'trellis-2', 'and it is trellis-2, the default here');
($st, $body) = http(DELETE => "/v1/3d/generations/$job->{id}", undef, @alice);
is($st, 200, 'and it is cancelled');
($state) = run_to_end($job->{id}, @alice);
is($state->{status}, 'failed', 'the cancelled job ends');
stop_server($pid, $srv);

# ---- an incomplete TRELLIS.2-Turbo (an empty directory): it is left out, the server starts
my $part = "$top/incomplete";
link_dir($part);
mkdir "$part/TRELLIS.2-Turbo" or die "$part/TRELLIS.2-Turbo: $!";
($pid, $srv) = start_server('incomplete', '--trellis2', $part);
ok(-S $SOCK, 'the server starts with an incomplete TRELLIS.2-Turbo') or BAIL_OUT('no server');
($st, $body) = http(GET => '/v1/models?kind=3d');
is_deeply([map { $_->{id} } eval { @{ $J->decode($body)->{data} } }], ['trellis-2'], 'and lists only trellis-2') or diag $body;
stop_server($pid, $srv);

# ---- --jobs: a record from before the models (no aux) is trellis-2
my $jobs = "$top/jobs";
mkdir $jobs or die "$jobs: $!";
mkdir "$jobs/3d" or die "$jobs/3d: $!";
my $old = '3d_' . ('0123456789abcdef' x 2);
my $rec = { id => $old, user => 'alice', created => 1700000000, status => 'completed', seconds => 12.5, bytes => 84,
            options => { format => 'glb', texture => JSON::PP::false, resolution => 512, remove_background => 'auto' },
            start => { resolution => 512, seed => 0, faces => 700000, texture_size => 4096, remove_background => 'auto', texture => 0,
                       format => 'glb' } };
open my $rh, '>:raw', "$jobs/3d/$old.json" or die "$jobs/3d/$old.json: $!";
print {$rh} $J->encode($rec) or die "$jobs/3d/$old.json: $!";
close $rh or die "$jobs/3d/$old.json: $!";
($pid, $srv) = start_server('jobs', '--trellis2', $dirt, '--jobs', $jobs);
ok(-S $SOCK, 'the server with --jobs and an old record listens') or BAIL_OUT('no server');
($st, $body) = http(GET => '/v1/3d/generations', undef, @alice);
my ($listed) = grep { $_->{id} eq $old } eval { @{ $J->decode($body)->{data} } };
ok($listed, 'the old record is listed as a job') or diag $body;
is($listed && $listed->{model}, 'trellis-2', 'and its model is trellis-2');
is($listed && $listed->{status}, 'completed', 'with its status');
stop_server($pid, $srv);

done_testing;
