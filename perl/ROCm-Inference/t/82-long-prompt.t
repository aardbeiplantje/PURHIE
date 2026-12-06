use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use Time::HiRes qw(sleep);

# A prompt that does not fit the context: the engine refuses it (no reply, nothing written), and the server answers 400
# before the reply starts, on the serial path and the batched one, for chat (plain and streamed) and raw completions. A
# prompt that fits, but leaves the context no room, ends with stop reason context_full. Needs a text model:
# ROCM_INFERENCE_TEST_MODEL.
my $path = $ENV{ROCM_INFERENCE_TEST_MODEL};
plan skip_all => 'set ROCM_INFERENCE_TEST_MODEL to run' unless $path && -f $path;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };
require ROCm::Inference;
plan skip_all => "the Minijinja module is not installed"
    unless ROCm::Inference::_require_minijinja();

my $CTX = 512;

# ---- the engine: generate with a prompt longer than the context, and one that leaves a few positions
{
    my $m = ROCm::Inference::load_model($path);
    ROCm::Inference::kv_cache_init($m, $CTX);
    my $prompt = sub { my ($n) = @_; [ map { 1000 + $_ % 500 } 0 .. $n - 1 ] };

    my $ok = eval { ROCm::Inference::generate($m, $prompt->($CTX + 88), { max_new_tokens => 20, temperature => 0 }); 1 };
    ok(!$ok, 'a prompt longer than the context is refused');
    like($@, qr/does not fit the context/, 'the refusal says so');
    ROCm::Inference::reset($m);

    my ($ids, $why) = ROCm::Inference::generate($m, $prompt->($CTX - 7), { max_new_tokens => 20, temperature => 0 });
    ok(scalar @$ids <= 8, 'a prompt that leaves 7 positions gives at most 8 tokens (the last one is not run)');
    is($why, ROCm::Inference::STOP_CONTEXT_FULL(), '... and stops at the context: context_full, not an empty reply');
    ROCm::Inference::reset($m);
}

# ---- the server: a prompt longer than the context is a 400, a short one is answered
my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/llm.sock";
my $J = JSON::PP->new->utf8->canonical;

sub http {
    my ($method, $target, $data) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $body = defined $data ? $J->encode($data) : '';
    print $c "$method $target HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
             . length($body) . "\r\n\r\n$body";
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = $head =~ m{^HTTP/1\.1 (\d+)};
    return ($status, $rest // '');
}

sub start_server {
    my (@extra) = @_;
    my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--model', $path,
        '--listen', $sock, '--ctx', $CTX, '--name', 'test-model', '--nolog', @extra;
    die "cannot start the server: $!" unless $pid;
    for (1 .. 6000) { last if -S $sock; sleep 0.1 }
    return ($pid, $srv);
}

sub stop_server {
    my ($pid, $srv) = @_;
    kill TERM => $pid;
    close $srv;
    unlink $sock;
}

my $long = join ' ', ('hello there') x 800;   # about 1600 tokens
my $short = join ' ', ('hello there') x 100;  # about 200 tokens

for my $parallel (1, 2) {
    my ($pid, $srv) = start_server('--parallel', $parallel);
    ok(-S $sock, "the server listens with --parallel $parallel");

    my ($st, $body) = http('POST', '/v1/chat/completions', {
        model => 'test-model', max_tokens => 20, temperature => 0,
        messages => [ { role => 'user', content => $long } ] });
    is($st, 400, "chat, --parallel $parallel: a prompt longer than the context is a 400") or diag $body;
    like($body, qr/maximum context length is $CTX tokens/, '... and the error says the limit');

    ($st, $body) = http('POST', '/v1/chat/completions', {
        model => 'test-model', max_tokens => 20, temperature => 0, stream => \1,
        messages => [ { role => 'user', content => $long } ] });
    is($st, 400, "chat streamed, --parallel $parallel: the same 400, before the stream starts") or diag $body;

    ($st, $body) = http('POST', '/v1/completions', { model => 'test-model', max_tokens => 20, temperature => 0, prompt => $long });
    is($st, 400, "raw completion, --parallel $parallel: a prompt longer than the context is a 400") or diag $body;

    ($st, $body) = http('POST', '/v1/chat/completions', {
        model => 'test-model', max_tokens => 20, temperature => 0,
        messages => [ { role => 'user', content => $short } ] });
    is($st, 200, "chat, --parallel $parallel: a short prompt is answered") or diag $body;
    ok(eval { $J->decode($body)->{choices}[0] } ? 1 : 0, '... with a choice');

    stop_server($pid, $srv);
}

done_testing;
