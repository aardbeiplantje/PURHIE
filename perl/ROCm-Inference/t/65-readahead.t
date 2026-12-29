use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use Time::HiRes qw(sleep time);
use POSIX ();

# bin/rocm-inference-server --models-dir: a request for a model that is not loaded starts the engine's load in steps
# (load_begin) and waits; each round of the server's loop reads the next pieces of the file in, the server answers
# other requests meanwhile and lists the model as loading (with its progress), and the request's load finishes once
# the file is read. Here INFERENCE_LOAD_SLOW_MS pads each 16 MB piece to 40 ms, so the read (a 0.6 GB model: about
# 40 pieces) is long enough to watch. Also: a client that leaves while it waits (the read goes on, and the next request
# loads at once), --no-readahead (no reading in steps), a SIGTERM during a read (the server exits at once), and the
# reading without io_uring (INFERENCE_LOAD_URING=0: the tick reads the pieces itself).
my $path = $ENV{ROCM_INFERENCE_TEST_MODEL};
plan skip_all => 'set ROCM_INFERENCE_TEST_MODEL to a GGUF model to run' unless $path && -f $path;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };
require ROCm::Inference;
plan skip_all => "Minijinja " . do { no warnings 'once'; $ROCm::Inference::MINIJINJA_VERSION } . " is not installed"
    unless ROCm::Inference::_require_minijinja();
my $pieces = int((-s $path) / (16 << 20)) + 1;
plan skip_all => "the model is too small to watch its read ($pieces pieces of 16 MB)" if $pieces < 30;
my $slow = 1.5 / $pieces * 1000;  # (ms a piece: about 1.5 s for the file)

my $dir = tempdir(CLEANUP => 1);
my $models = "$dir/models";
mkdir $models or die;
symlink $path, "$models/$_.gguf" or die for qw(alpha beta gamma);
my $sock = "$dir/llm.sock";
my $J = JSON::PP->new->utf8->canonical;

sub send_req {
    my ($method, $url, $data) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $body = defined $data ? $J->encode($data) : '';
    print $c "$method $url HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
             . length($body) . "\r\n\r\n$body";
    return $c;
}

sub answer {
    my ($c) = @_;
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c> // '', 2;
    my ($status) = ($head // '') =~ m{^HTTP/1\.1 (\d+)};
    return ($status // 0, $rest);
}

sub http { answer(send_req(@_)) }

sub models {
    my ($st, $body) = http(GET => '/v1/models');
    return { map { $_->{id} => $_ } @{ $J->decode($body)->{data} } };
}

sub chat_req {
    my ($model) = @_;
    return send_req(POST => '/v1/chat/completions', { model => $model, temperature => 0, max_tokens => 8,
        chat_template_kwargs => { enable_thinking => JSON::PP::false },
        messages => [ { role => 'user', content => 'Name a primary color.' } ] });
}

sub server_log { open my $fh, '<', "$dir/server.log" or return ''; local $/; <$fh> // '' }

# the log's lines for a model (its JSON lines), of an event and a message that matches
sub lines {
    my ($id, $event, $re) = @_;
    open my $fh, '<', "$dir/server.log" or return ();
    return grep { ($_->{model} // '') eq $id && ($_->{event} // '') eq $event && ($_->{msg} // '') =~ $re }
           map { my $l = eval { $J->decode($_) }; $l ? $l : () } <$fh>;
}

sub reads { scalar lines($_[0], 'read-ahead', qr/^reading [\d.]+ GB in steps/) }  # the reads in steps begun for a model
sub read_ends { scalar lines($_[0], 'read-ahead', qr/^read in [\d.]+ s/) }

# the server, its log in server.log, each piece of a read padded to $slow ms
sub start {
    my @extra = @_;
    unlink $sock, "$dir/server.log";
    local $ENV{INFERENCE_LOAD_SLOW_MS} = $slow;
    open my $save, '>&', \*STDERR or die;
    open STDERR, '>', "$dir/server.log" or die;
    my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--models-dir', $models,
        '--listen', $sock, '--ctx', 2048, '--log-level', 'info', '--log-format', 'json', '--parallel', 1, @extra;
    open STDERR, '>&', $save or die;
    die "cannot start the server: $!" unless $pid;
    for (1 .. 600) { last if -S $sock; sleep 0.1 }
    ok(-S $sock, 'the server listens') or BAIL_OUT('no server: ' . server_log());
    return ($pid, $srv);
}

sub stop {
    my ($pid, $srv) = @_;
    kill 'TERM', $pid;
    close $srv;
    return $?;
}

# the server's CPU time so far (s)
sub cpu_s {
    my ($pid) = @_;
    open my $f, '<', "/proc/$pid/stat" or return 0;
    my @f = split ' ', (scalar <$f>) =~ s/^.*\) //sr;  # (after "pid (name) ": utime and stime are the 12th and 13th)
    return ($f[11] + $f[12]) / POSIX::sysconf(POSIX::_SC_CLK_TCK());
}

# 1. A chat for alpha: read in steps (about 1.5 s), answered after; meanwhile the server answers, lists alpha loading,
# and does not spin (the reads on io_uring wake it: its CPU time while it waits)
sub watch_read {
    my ($way, $pid) = @_;
    my $t0 = time;
    my $c = chat_req('alpha');
    sleep 0.2;
    my $cpu0 = cpu_s($pid);
    sleep 0.6;
    my $cpu = cpu_s($pid) - $cpu0;
    cmp_ok($cpu, '<', 0.25, sprintf('%s: the server does not spin during the read (%.2f s of CPU in 0.6 s)', $way, $cpu));
    my $t1 = time;
    my $m = models();
    my $list_s = time - $t1;
    cmp_ok($list_s, '<', 0.5, sprintf('%s: /v1/models answers during the read (%.2f s)', $way, $list_s));
    is($m->{alpha}{status}{value}, 'loading', "$way: alpha is listed loading while its file is read");
    my $p = $m->{alpha}{status}{progress} // -1;
    ok($p > 0 && $p < 1, "$way: with the part read in ($p)");
    is($m->{beta}{status}{value}, 'unloaded', "$way: beta unloaded");
    ok(!exists $m->{beta}{status}{progress}, "$way: without a progress");
    my ($st, $body) = answer($c);
    my $took = time - $t0;
    is($st, 200, "$way: the chat is answered once alpha is loaded") or diag($body);
    cmp_ok($took, '>=', 1.2, sprintf('%s: after the read (%.2f s)', $way, $took));
    cmp_ok($took, '<', 4, "$way: and soon after it");
    is(reads('alpha'), 1, "$way: the log says the read in steps started") or diag(server_log());
    is(read_ends('alpha'), 1, "$way: and that it ended");
    is(scalar lines('alpha', 'wait', qr/files to be read/), 1, "$way: and that the request waited for it, once");
    is(models()->{alpha}{status}{value}, 'loaded', "$way: alpha loaded");
}

{
    my ($pid, $srv) = start();
    watch_read('io_uring', $pid);
    my $st;

    # 2. alpha again: loaded, no new read
    ($st) = answer(chat_req('alpha'));
    is($st, 200, 'a second chat for alpha');
    is(reads('alpha'), 1, 'no read for a loaded model');

    # 3. A client that leaves while it waits: the read goes on, the request ends; the next one loads at once
    my $gone = chat_req('beta');
    sleep 0.3;
    close $gone;
    for (1 .. 50) { last if read_ends('beta'); sleep 0.1 }
    is(read_ends('beta'), 1, 'the read for beta ended after its client left');
    is(models()->{beta}{status}{value}, 'unloaded', 'beta is not loaded for a client that left');
    my $t0 = time;
    ($st) = answer(chat_req('beta'));
    is($st, 200, 'the next chat for beta is answered');
    is(reads('beta'), 1, 'without a second read (the file was read)');
    cmp_ok(time - $t0, '<', 1.0, sprintf('so at once (%.2f s)', time - $t0));

    # 4. SIGTERM during a read: the server exits at once (the load in steps is dropped)
    my $c3 = chat_req('gamma');
    for (1 .. 20) { last if reads('gamma'); sleep 0.05 }
    is(models()->{gamma}{status}{value}, 'loading', 'the read for gamma is going on');
    $t0 = time;
    is(stop($pid, $srv), 0, 'SIGTERM during a read: the server exits 0');
    cmp_ok(time - $t0, '<', 1.0, sprintf('at once, without waiting for the read (%.2f s)', time - $t0));
    is(read_ends('gamma'), 0, 'the read did not go on to its end');
    close $c3;
}

# 5. Without io_uring (INFERENCE_LOAD_URING=0): the tick reads the pieces itself, the same as seen from outside
{
    local $ENV{INFERENCE_LOAD_URING} = 0;
    my ($pid, $srv) = start();
    watch_read('without io_uring', $pid);
    stop($pid, $srv);
}

# 6. A chat with a picture waits for the read: its body (3 MB, one string with an escape in it, which takes seconds to
# decode) is read once, not again each round, so the server answers the others and the read goes on at its pace
{
    my ($pid, $srv) = start();
    my $c = send_req(POST => '/v1/chat/completions', { model => 'alpha', max_tokens => 1, messages => [ { role => 'user', content => [
        { type => 'text', text => 'What is this?' },
        { type => 'image_url', image_url => { url => "data:image/png;base64,\n" . 'QUJD' x 750_000 } } ] } ] });
    for (1 .. 200) { last if lines('alpha', 'wait', qr/files to be read/); sleep 0.05 }
    my $t0 = time;
    my $worst = 0;
    for (1 .. 5) {
        my $t1 = time;
        models();
        $worst = time - $t1 if time - $t1 > $worst;
    }
    cmp_ok($worst, '<', 0.5, sprintf('a waiting chat with a picture does not hold the server (%.2f s at most)', $worst));
    for (1 .. 400) { last if read_ends('alpha'); sleep 0.05 }
    cmp_ok(time - $t0, '<', 4, sprintf('nor the read (%.2f s)', time - $t0));
    my ($st, $body) = answer($c);
    is($st, 400, 'the model has no vision tower: 400 once it is loaded') or diag($body);
    stop($pid, $srv);
}

# 7. --no-readahead: the load reads the file itself, at once, not in steps
{
    my ($pid, $srv) = start('--no-readahead');
    my ($st) = answer(chat_req('alpha'));
    is($st, 200, '--no-readahead: the chat is answered');
    is(reads('alpha'), 0, 'without a read in steps');
    stop($pid, $srv);
}

done_testing;
