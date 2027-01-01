use strict;
use warnings;
use Test::More;

use Cwd qw(abs_path);
use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use JSON::PP ();
use Socket qw(SOCK_STREAM);
use Time::HiRes qw(sleep);

# GET and POST /v1/gpu/share: the percentage reaches the file libgpushare.so reads, a bad one is refused, and without the
# library the answer is a 503. With a model too (ROCM_INFERENCE_TEST_MODEL): a reply whose share changes on the way is the
# same text as one at 100%.
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };
require ROCm::Inference;
plan skip_all => "Minijinja is not installed" unless ROCm::Inference::_require_minijinja();
my ($lib) = grep { defined && -f } $ENV{GPU_SHARE_LIB}, '../../build/libgpushare.so';
plan skip_all => 'no libgpushare.so (make gpu_share)' unless $lib;
$lib = abs_path($lib);

my $dir = tempdir(CLEANUP => 1);
my $J = JSON::PP->new->utf8->canonical;
my $model = $ENV{ROCM_INFERENCE_TEST_MODEL};
my ($sock, $pid, $srv);

sub start {
    my ($name, %env) = @_;
    $sock = "$dir/$name.sock";
    mkdir "$dir/models" or die "mkdir: $!" unless -d "$dir/models";
    local @ENV{qw(LD_PRELOAD GPU_SHARE_FILE)} = @env{qw(LD_PRELOAD GPU_SHARE_FILE)};
    delete @ENV{ grep { !defined $env{$_} } qw(LD_PRELOAD GPU_SHARE_FILE) };
    $pid = open $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server',
        ($model ? ('--model', $model) : ('--models-dir', "$dir/models")), '--listen', $sock, '--no-health', '--nolog';
    die "cannot start the server: $!" unless $pid;
    for (1 .. 600) { last if -S $sock || waitpid($pid, 1) == $pid; sleep 0.1 }  # (1: WNOHANG; a server that died is not waited for)
    return -S $sock;
}
sub stop { kill TERM => $pid; close $srv }
sub request {
    my ($method, $path, $body) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    $body = defined $body ? $J->encode($body) : '';
    print $c "$method $path HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: "
             . length($body) . "\r\n\r\n$body";
    return $c;
}
sub answer {
    my ($c) = @_;
    my $r = do { local $/; <$c> } // '';
    my ($status) = $r =~ m{\AHTTP/1\.\d (\d+)};
    return ($status, eval { $J->decode($r =~ s/\A.*?\r\n\r\n//sr) });
}

ok(start('with', LD_PRELOAD => $lib, GPU_SHARE_FILE => "$dir/share"), 'the server listens') or BAIL_OUT('no server');
{ open my $h, '>', "$dir/share" or die $!; print $h "100\n"; close $h }
my ($s, $a) = answer(request(GET => '/v1/gpu/share'));
is_deeply([$s, $a], [200, { object => 'gpu.share', percent => 100 }], 'the share at the start');
($s, $a) = answer(request(POST => '/v1/gpu/share', { percent => 20 }));
is_deeply([$s, $a->{percent}], [200, 20], 'set to 20%');
is(do { open my $h, '<', "$dir/share" or die $!; scalar <$h> }, "20\n", 'the file the library reads has it');
for my $bad (0, 101, -5, 2.5, 'half', undef, [20]) {
    ($s, $a) = answer(request(POST => '/v1/gpu/share', { percent => $bad }));
    is($s, 400, 'refused: ' . $J->allow_nonref->encode($bad));
}
($s, $a) = answer(request(GET => '/v1/gpu/share'));
is($a->{percent}, 20, 'a refused value changes nothing');

SKIP: {
    skip 'set ROCM_INFERENCE_TEST_MODEL to a GGUF model to run', 2 unless $model;
    my $chat = { messages => [{ role => 'user', content => 'Write a long story about a lighthouse keeper.' }], temperature => 0, max_tokens => 200 };
    my $share = sub { my ($st) = answer(request(POST => '/v1/gpu/share', { percent => $_[0] })); $st };
    my $text = sub { my $m = $_[1]{choices}[0]{message} // {}; ($m->{reasoning_content} // '') . '|' . ($m->{content} // '') };
    $share->(100);
    my $want = $text->(answer(request(POST => '/v1/chat/completions', $chat)));
    my $c = request(POST => '/v1/chat/completions', $chat);
    my @st = map { sleep 0.5; $share->($_) } 20, 5, 60;
    is_deeply(\@st, [200, 200, 200], 'the share is set while a reply is written');
    my $got = $text->(answer($c));
    ok(length $want > 100 && $got eq $want, 'its text is the one of 100%') or diag("$want\n--\n$got");
}
stop();

ok(start('without'), 'a server without the library listens');
($s) = answer(request(GET => '/v1/gpu/share'));
is($s, 503, 'GET says that the share cannot be set');
($s) = answer(request(POST => '/v1/gpu/share', { percent => 20 }));
is($s, 503, 'POST too');
stop();
done_testing;
