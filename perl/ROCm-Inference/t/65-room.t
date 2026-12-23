use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use Time::HiRes qw(sleep time);

# A chat model that does not fit in memory (room_for): refused with the figures and nothing unloaded for it, when it cannot fit;
# made to wait while a busy model holds the memory; loaded when the memory is there. The server reads the memory available from
# a file of the test's (ROCM_INFERENCE_MEMINFO).
my $path = $ENV{ROCM_INFERENCE_TEST_MODEL};
plan skip_all => 'set ROCM_INFERENCE_TEST_MODEL to a GGUF model to run' unless $path && -f $path;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };
require ROCm::Inference;
plan skip_all => "Minijinja $ROCm::Inference::MINIJINJA_VERSION is not installed"
    unless ROCm::Inference::_require_minijinja();

my $dir = tempdir(CLEANUP => 1);
my $models = "$dir/models";
mkdir $models or die "$models: $!";
symlink $path, "$models/$_.gguf" or die "$models/$_.gguf: $!" for qw(alpha beta);
my $sock = "$dir/llm.sock";
my $log = "$dir/server.log";
my $J = JSON::PP->new->utf8->canonical;

sub available {
    my ($gb) = @_;
    open my $fh, '>', "$dir/meminfo.new" or die "$dir/meminfo.new: $!";
    printf $fh "MemAvailable: %d kB\n", $gb * 2**20 or die "$dir/meminfo.new: $!";
    close $fh or die "$dir/meminfo.new: $!";
    rename "$dir/meminfo.new", "$dir/meminfo" or die "$dir/meminfo: $!";
}
sub ask {  # a request sent: its socket
    my ($method, $url, $data) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $body = defined $data ? $J->encode($data) : '';
    print $c "$method $url HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " . length($body) . "\r\n\r\n$body"
        or die "send: $!";
    $c->flush;
    return $c;
}
sub answer {
    my ($c) = @_;
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c> // '', 2;
    my ($status) = ($head // '') =~ m{^HTTP/1\.1 (\d+)};
    return ($status // 0, $rest // '');
}
sub chat_ask {
    my ($model, %x) = @_;
    return ask(POST => '/v1/chat/completions', { model => $model, max_tokens => 4, temperature => 0,
        messages => [ { role => 'user', content => 'Name a primary color.' } ], %x });
}
sub state_of { my (undef, $b) = answer(ask(GET => '/v1/models')); return { map { $_->{id} => $_->{status}{value} } @{ $J->decode($b)->{data} } } }
sub log_text { open my $fh, '<', $log or die "$log: $!"; local $/; return scalar <$fh> }

my $file = (-s $path) / 2**30;
my $kv = ROCm::Inference::model_info($path)->{kv_bytes_per_token} * 4096 * 2 / 2**30;  # --ctx 4096 --parallel 2, f16
my $need = $file + $kv + 4;  # and the margin

available(100);
my $pid = fork() // die "fork: $!";
if (!$pid) {
    open STDOUT, '>', $log or die "$log: $!";
    open STDERR, '>&', \*STDOUT or die "stderr: $!";
    $ENV{ROCM_INFERENCE_MEMINFO} = "$dir/meminfo";
    exec $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--models-dir', $models, '--listen', $sock, '--ctx', 4096,
        '--kv-type', 'f16', '--parallel', 2, '--no-readahead', '--log-level', 'info' or die "exec: $!";
}
END { if ($pid) { local $?; kill TERM => $pid; waitpid $pid, 0 } }
for (1 .. 300) { last if -S $sock; sleep 0.1 }
ok(-S $sock, 'the server listens') or BAIL_OUT('no server: ' . log_text());

my ($st, $body) = answer(chat_ask('alpha'));
is($st, 200, 'memory enough: alpha answers');

available(0.5);
($st, $body) = answer(chat_ask('beta'));
is($st, 503, 'beta cannot fit, alpha unloaded or not: refused');
like($J->decode($body)->{error}{message}, qr/not enough memory for beta: it needs \d+\.\d GB .* \d+\.\d GB can be made available/, 'with the figures');
is(state_of()->{alpha}, 'loaded', 'nothing was unloaded for it');
($st) = answer(chat_ask('alpha'));
is($st, 200, 'alpha still answers');

# room for one of the two: beta waits while alpha answers
available($need - 0.3);
my $long = chat_ask('alpha', max_tokens => 3000, stream => JSON::PP::true, ignore_eos => JSON::PP::true,
                    messages => [ { role => 'user', content => 'Count from one to one thousand in words, all of them.' } ]);
sysread $long, my $first, 4096;  # (it runs)
my $wait = chat_ask('beta');
sleep 0.5;
my $s = state_of();
is($s->{alpha}, 'loaded', 'alpha is busy: it stays');
is($s->{beta}, 'unloaded', 'beta waits for it');
like(log_text(), qr/waits for alpha to be idle: no room next to it/, 'the log says so');
close $long;  # (its client leaves: alpha is idle)
for (1 .. 100) { last if log_text() =~ /alpha +cancel/; sleep 0.05 }
available(100);
($st) = answer($wait);
is($st, 200, 'beta answers once alpha is idle');

# room by the estimate once the idle beta is unloaded, but not by what is measured after it (the test's file stays): refused too
available($need - 0.3);
($st, $body) = answer(chat_ask('alpha'));
is($st, 503, 'still short after the unload: refused');
is(state_of()->{beta}, 'unloaded', 'beta was unloaded for it');
available(100);
($st) = answer(chat_ask('alpha'));
is($st, 200, 'and loaded when the memory is there');
unlike(log_text(), qr/still referenced/, 'no model kept after an unload');
done_testing;
