use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use POSIX ();
use Time::HiRes qw(sleep time);

# bin/rocm-inference-server --models-dir: a request for a model that is not loaded has a child read its file into the
# page cache first (dd into /dev/null), and waits; the server answers other requests meanwhile, lists the model as
# loading, and loads it once the read ends. Here dd is a wrapper on PATH that waits 1.5 s before the real dd, so the
# read is long enough to watch. Also: a client that leaves while it waits (the read goes on, and the next request loads
# at once), --no-readahead (no dd), and a SIGTERM during a read (the child's process group ends with the server).
my $path = $ENV{ROCM_INFERENCE_TEST_MODEL};
plan skip_all => 'set ROCM_INFERENCE_TEST_MODEL to a GGUF model to run' unless $path && -f $path;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };
require ROCm::Inference;
plan skip_all => "Minijinja " . do { no warnings 'once'; $ROCm::Inference::MINIJINJA_VERSION } . " is not installed"
    unless ROCm::Inference::_require_minijinja();
my ($real_dd) = grep { -x } map { "$_/dd" } split /:/, $ENV{PATH};
plan skip_all => 'no dd on PATH' unless $real_dd;

my $dir = tempdir(CLEANUP => 1);
my $models = "$dir/models";
mkdir $models or die;
symlink $path, "$models/$_.gguf" or die for qw(alpha beta gamma);
mkdir "$dir/bin" or die;
{
    open my $fh, '>', "$dir/bin/dd" or die;
    print $fh "#!/bin/sh\necho \"\$\$ \$*\" >> $dir/dd.log\nsleep 1.5\nexec $real_dd \"\$@\"\n";
    close $fh;
    chmod 0755, "$dir/bin/dd" or die;
}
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

sub dd_calls {  # the wrapper's lines (a count in scalar context)
    my @l;
    if (open my $fh, '<', "$dir/dd.log") { @l = <$fh>; chomp @l }
    return wantarray ? @l : scalar @l;
}

sub server_log { open my $fh, '<', "$dir/server.log" or return ''; local $/; <$fh> // '' }

# the server, with the wrapper first on PATH and its log in server.log
sub start {
    my @extra = @_;
    unlink $sock, "$dir/server.log";
    local $ENV{PATH} = "$dir/bin:$ENV{PATH}";
    open my $save, '>&', \*STDERR or die;
    open STDERR, '>', "$dir/server.log" or die;
    my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--models-dir', $models,
        '--listen', $sock, '--ctx', 2048, '--log-level', 'info', '--parallel', 1, @extra;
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

# 1. A chat for alpha: read ahead (1.5 s and more), answered after; meanwhile the server answers and lists alpha loading
{
    my ($pid, $srv) = start();
    my $t0 = time;
    my $c = chat_req('alpha');
    sleep 0.3;
    my $t1 = time;
    my $m = models();
    my $list_s = time - $t1;
    cmp_ok($list_s, '<', 1, sprintf('/v1/models answers during the read (%.2f s)', $list_s));
    is($m->{alpha}{status}{value}, 'loading', 'alpha is listed loading while its file is read');
    is($m->{beta}{status}{value}, 'unloaded', 'beta unloaded');
    my ($st, $body) = answer($c);
    my $took = time - $t0;
    is($st, 200, 'the chat is answered once alpha is loaded') or diag($body);
    cmp_ok($took, '>=', 1.5, sprintf('after the read (%.2f s)', $took));
    my @dd = dd_calls();
    is(scalar(grep { m{if=\Q$models\E/alpha\.gguf of=/dev/null bs=16M} } @dd), 1, 'dd read alpha\'s file into /dev/null')
        or diag(join "\n", @dd);
    my $log = server_log();
    like($log, qr/read-ahead.*reading [\d.]+ GB ahead of the load \(alpha\.gguf\)/, 'the log says the read started');
    like($log, qr/read-ahead.*read in [\d.]+ s/, 'and that it ended');
    is(models()->{alpha}{status}{value}, 'loaded', 'alpha loaded');

    # 2. alpha again: loaded, no new read
    ($st) = answer(chat_req('alpha'));
    is($st, 200, 'a second chat for alpha');
    is(scalar(dd_calls()), scalar(@dd), 'no read for a loaded model');

    # 3. A client that leaves while it waits: the read goes on, the request ends; the next one loads at once
    my $gone = chat_req('beta');
    sleep 0.3;
    close $gone;
    sleep 2.5;  # (the read ends: 1.5 s and the file)
    like(server_log(), qr/beta.*read-ahead.*read in/s, 'the read for beta ended after its client left');
    is(models()->{beta}{status}{value}, 'unloaded', 'beta is not loaded for a client that left');
    my $n = dd_calls();
    $t0 = time;
    ($st) = answer(chat_req('beta'));
    is($st, 200, 'the next chat for beta is answered');
    is(scalar(dd_calls()), $n, 'without a second read (the files were read)');
    cmp_ok(time - $t0, '<', 1.5, sprintf('so at once (%.2f s)', time - $t0));

    # 4. SIGTERM during a read: the server exits at once, and the child's process group (sh, the wrapper, sleep) ends
    my $c3 = chat_req('gamma');
    sleep 0.3;
    my ($wrapper) = map { /^(\d+) .*gamma/ ? $1 : () } dd_calls();
    ok($wrapper && kill(0, $wrapper), 'the read for gamma is running');
    $t0 = time;
    is(stop($pid, $srv), 0, 'SIGTERM during a read: the server exits 0');
    cmp_ok(time - $t0, '<', 1.5, sprintf('at once, without waiting for the read (%.2f s)', time - $t0));
    sleep 0.1;
    ok(!kill(0, $wrapper), 'the read\'s processes ended with it');
    close $c3;
}

# 5. --no-readahead: the load reads the file itself, no dd
{
    unlink "$dir/dd.log";
    my ($pid, $srv) = start('--no-readahead');
    my ($st) = answer(chat_req('alpha'));
    is($st, 200, '--no-readahead: the chat is answered');
    is(scalar(dd_calls()), 0, 'without a read ahead');
    stop($pid, $srv);
}

done_testing;
