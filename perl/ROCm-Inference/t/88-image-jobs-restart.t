use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use MIME::Base64 qw(encode_base64);
use Time::HiRes qw(sleep time);

# --jobs DIR keeps the image and audio jobs over a restart of the server (DIR/images). First without a model: records written by hand
# are read at the start (a finished job's answer, one user's jobs, and each reason a job does not go on). Then, with
# ROCM_INFERENCE_TEST_FLUX2=DIR (FLUX.2 klein 4B's directory), real jobs: the server is killed while one runs; the next one starts it
# again before the queue, and the pictures are those of an undisturbed run, byte for byte; killed twice, the job ends as failed.
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };

my $dir = tempdir(CLEANUP => 1);
my $J = JSON::PP->new->utf8->canonical;
my ($sock, $pid, $srv, $n) = (undef, undef, undef, 0);
mkdir $_ or die "$_: $!" for "$dir/models", "$dir/jobs", "$dir/jobs/images";
my $kept = "$dir/jobs/images";

sub start {
    my (@opt) = @_;
    $sock = "$dir/s" . ++$n . '.sock';
    $pid = open $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--models-dir', "$dir/models",
        '--jobs', "$dir/jobs", '--listen', $sock, '--nolog', @opt;
    die "cannot start the server: $!" unless $pid;
    for (1 .. 1200) { last if -S $sock; sleep 0.1 }
    ok(-S $sock, "server $n listens") or BAIL_OUT('no server');
}
sub stop {
    my ($sig) = @_;
    return unless $pid;
    kill $sig, $pid;
    close $srv;  # (waits for it)
    $pid = undef;
}
END { my $rc = $?; stop('KILL'); $? = $rc }
sub http {  # (status, body, head)
    my ($method, $target, $data, $user) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $body = defined $data ? $J->encode($data) : '';
    print $c "$method $target HTTP/1.1\r\nHost: x\r\nConnection: close\r\n" . (defined $user ? "X-Remote-User: $user\r\n" : '')
        . "Content-Type: application/json\r\nContent-Length: " . length($body) . "\r\n\r\n$body";
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = ($head // '') =~ m{^HTTP/1\.1 (\d+)};
    return ($status, $rest // '', $head);
}
sub state_of { my ($st, $body) = http(GET => "/v1/images/jobs/$_[0]"); return eval { $J->decode($body) } // {} }
sub wait_for {  # the job's state once $ok says so, or after $secs
    my ($id, $ok, $secs) = @_;
    my $until = time + $secs;
    my $j = state_of($id);
    while (!$ok->($j) && time < $until) { sleep 0.05; $j = state_of($id) }
    return $j;
}
sub ended { $_[0]{status} !~ /\A(?:queued|in_progress)\z/ }
sub put { my ($name, $bytes) = @_; open my $fh, '>:raw', "$kept/$name" or die "$name: $!"; print {$fh} $bytes; close $fh or die "$name: $!" }
sub slurp { open my $fh, '<:raw', $_[0] or return undef; local $/; return scalar <$fh> }
sub record {
    my ($id, %r) = @_;
    put("$id.json", $J->encode({ id => $id, user => '', created => time, model => 'flux2-klein-4b', kind => 'flux2-4b', staged => 1,
                                 prompt => "a caf\x{e9}", options => { size => '256x256', steps => 4, seed => 1, response_format => 'png' }, %r }));
}

# ---- records written by hand, no model
record('img_1_1', status => 'completed', ctype => 'image/png', bytes => 9, t0 => 1, ended => 3);
put('img_1_1.out', "PNG-BYTES");
record('img_1_2', status => 'completed', ctype => 'image/png', bytes => 9);
record('img_1_3', status => 'queued');
record('img_1_4', status => 'in_progress', began => 1, reruns => 1);
record('img_1_5', status => 'in_progress', began => 1, cancel => 1, options => { edit => JSON::PP::true });
put('img_1_5.image', 'a picture');
record('img_1_6', status => 'completed', ctype => 'image/png', bytes => 3, user => 'bob');
put('img_1_6.out', 'BOB');
record("aud_1_10", status => "completed", ctype => "audio/wav", bytes => 4, model => "audioldm2", kind => "audioldm2");
put("aud_1_10.out", "RIFF");
put('img_1_7.json', '{"id": "img_1_7", "sta');
put('img_1_8.out', 'no record');
put('img_1_9.json.part', '{');
put('notes.txt', 'not a job');
start();
my ($st, $body, $head) = http(GET => '/v1/images/jobs/img_1_1/content');
is_deeply([ $st, $body ], [ 200, 'PNG-BYTES' ], 'a finished job has its answer after the restart');
like($head, qr{^Content-Type: image/png}mi, '  with its type');
is(state_of('img_1_1')->{seconds}, 2, '  and its state');
is(state_of('img_1_2')->{status}, 'failed', 'a finished job without its answer is failed');
like(state_of('img_1_3')->{error}, qr/without its model, flux2-klein-4b/, 'a queued job whose model is gone is failed, with the reason');
like(state_of('img_1_4')->{error}, qr/stopped twice/, 'a job that ran at two stops is not started again');
is(state_of('img_1_5')->{status}, 'cancelled', 'a job being cancelled is cancelled');
ok(!-e "$kept/img_1_5.image", '  and its picture is gone');
is((http(GET => '/v1/images/jobs/img_1_6'))[0], 404, "another user's job is not seen");
is((http(GET => '/v1/images/jobs/img_1_6/content', undef, 'bob'))[1], 'BOB', '  its user has it');
is((http(GET => "/v1/audio/jobs/aud_1_10/content"))[1], "RIFF", "an audio job has its answer too");
is(scalar @{ $J->decode((http(GET => '/v1/images/jobs'))[1])->{data} }, 5, 'the list has the five jobs of the user');
is(join(' ', grep { -e "$kept/$_" } qw(img_1_7.json img_1_8.out img_1_9.json.part)), '', 'broken and leftover files are removed');
is(slurp("$kept/notes.txt"), 'not a job', 'a file that is no job is left alone');
is($J->decode(slurp("$kept/img_1_3.json"))->{status}, 'failed', 'the new states are on disk');
stop('TERM');

# ---- 32 finished jobs are kept: the older ones go, with their files
for my $i (10 .. 49) { record("img_2_$i", status => 'completed', ctype => 'image/png', bytes => 1, created => 1000 + $i); put("img_2_$i.out", 'x') }
start();
my @left = grep { /\.json\z/ } do { opendir my $dh, $kept or die $!; readdir $dh };
is(scalar @left, 32, '32 finished jobs are kept');
ok(!-e "$kept/img_2_10.out" && -e "$kept/img_2_49.out", '  the oldest went, with its answer');
stop('TERM');

# ---- a jobs directory that cannot be made: the server serves without it
{
    open my $fh, '>', "$dir/file" or die $!;
    close $fh;
    start('--jobs', "$dir/file/jobs");
    is((http(GET => '/v1/images/jobs'))[0], 200, 'a jobs directory that cannot be made does not stop the server');
    stop('TERM');
}

# ---- real jobs
SKIP: {
    my $flux = $ENV{ROCM_INFERENCE_TEST_FLUX2};
    skip 'set ROCM_INFERENCE_TEST_FLUX2 to the FLUX.2 klein 4B directory to run the jobs', 1 unless $flux && -d $flux;
    my @F = ('--flux2', $flux);
    my %base = (model => 'flux2-klein-4b', response_format => 'png');
    my $post = sub {
        my ($s, $b) = http(POST => '/v1/images/jobs', { %base, @_ });
        is($s, 202, 'a job is queued') or diag $b;
        return $J->decode($b)->{id};
    };
    my $content = sub { my ($s, $b) = http(GET => "/v1/images/jobs/$_[0]/content"); return $s == 200 ? $b : "HTTP $s $b" };
    start(@F);
    my @small = (prompt => "a caf\x{e9} by the sea", size => '256x256', steps => 2, seed => 5);
    my @long = (prompt => 'a red boat', size => '512x512', steps => 12, seed => 7);
    my @ref = map { $post->(@$_) } \@small, \@long;
    is(wait_for($_, \&ended, 200)->{status}, 'completed', 'an undisturbed run') for @ref;
    my ($small, $long) = map { $content->($_) } @ref;
    my @edit = (prompt => 'make it night', image => encode_base64($small, ''), size => '256x256', steps => 2, seed => 3);
    my $eref = $post->(@edit);
    is(wait_for($eref, \&ended, 100)->{status}, 'completed', 'an undisturbed edit');
    my $edited = $content->($eref);

    my ($a, $b, $c, $d) = ($post->(@long), $post->(@edit), $post->(@small), $post->(@small));
    http(DELETE => "/v1/images/jobs/$d");
    my $j = wait_for($a, sub { ($_[0]{progress}{step} // 0) >= 2 }, 60);
    is($j->{status}, 'in_progress', 'the long job runs (' . ($j->{progress}{step} // '?') . ' steps done), two jobs wait');
    ok(-s "$kept/$b.image", "  the edit's picture is on disk");
    stop('KILL');
    start(@F);
    is($content->($ref[0]), $small, 'after the kill: a job finished before has the same answer');
    is(state_of($d)->{status}, 'cancelled', '  a cancelled job stays cancelled');
    $j = wait_for($a, sub { $_[0]{status} eq 'in_progress' }, 60);
    is($j->{status}, 'in_progress', '  the job that ran is started again');
    is_deeply([ map { state_of($_)->{position} } $b, $c ], [ 1, 2 ], '  the others wait behind it in their order');
    is(wait_for($_, \&ended, 200)->{status}, 'completed', '  completed') for $a, $b, $c;
    ok($content->($a) eq $long, '  the picture started again is that of an undisturbed run, byte for byte');
    ok($content->($b) eq $edited, '  the edit that waited too');
    ok($content->($c) eq $small, '  and the picture that waited');
    ok(!-e "$kept/$b.image", "  the edit's picture is gone from the disk");

    my $e = $post->(@long);
    wait_for($e, sub { ($_[0]{progress}{step} // 0) >= 1 }, 60);
    stop('TERM');
    start(@F);
    is(wait_for($e, sub { ($_[0]{progress}{step} // 0) >= 1 }, 60)->{status}, 'in_progress', 'stopped by SIGTERM: started again');
    stop('KILL');
    start(@F);
    like(state_of($e)->{error}, qr/stopped twice/, '  stopped again while it ran: failed, not started a third time');
    ok($content->($a) eq $long, '  an answer is there after several restarts');
    stop('TERM');
}
done_testing();
