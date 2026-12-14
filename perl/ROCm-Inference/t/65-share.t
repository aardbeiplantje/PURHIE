use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use IO::Select;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use Time::HiRes qw(sleep time);

# bin/rocm-inference-server shares the device by time among the models with work (ROCm::Inference::Share): each round the
# one that has had the least of it steps, and while it is shared a model's prompt goes in by chunks that take about
# --share-step-ms. So a small model's stream keeps going while a larger one prefills a long prompt: before, the two took
# a step each in turn, and the small one got one token per chunk of the large one's prompt. Two models: alpha
# (ROCM_INFERENCE_TEST_MODEL) and beta, a larger one (ROCM_INFERENCE_TEST_MODEL_2).
my $path = $ENV{ROCM_INFERENCE_TEST_MODEL};
my $path2 = $ENV{ROCM_INFERENCE_TEST_MODEL_2};
plan skip_all => 'set ROCM_INFERENCE_TEST_MODEL to a GGUF model to run' unless $path && -f $path;
plan skip_all => 'set ROCM_INFERENCE_TEST_MODEL_2 to a larger GGUF model to run' unless $path2 && -f $path2;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };
require ROCm::Inference;
plan skip_all => "Minijinja " . do { no warnings 'once'; $ROCm::Inference::MINIJINJA_VERSION } . " is not installed"
    unless ROCm::Inference::_require_minijinja();

my $dir = tempdir(CLEANUP => 1);
my $models = "$dir/models";
mkdir $models or die;
symlink $path, "$models/alpha.gguf" or die;
symlink $path2, "$models/beta.gguf" or die;
my $sock = "$dir/llm.sock";
my $J = JSON::PP->new->utf8->canonical;

sub chat {  # a streamed chat, read as it comes (pump)
    my ($model, $content, $max) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $body = $J->encode({ model => $model, temperature => 0, max_tokens => $max, stream => JSON::PP::true,
        chat_template_kwargs => { enable_thinking => JSON::PP::false }, messages => [ { role => 'user', content => $content } ] });
    print $c "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
             . length($body) . "\r\n\r\n$body";
    $c->blocking(0);
    return { c => $c, buf => '', t => [], all => '' };
}

sub pump {  # the streams' tokens (their times) until $until, or until the last of them ends
    my ($until, @s) = @_;
    while (time < $until && grep { !$_->{done} } @s) {
        my @r = IO::Select->new(map { $_->{c} } grep { !$_->{done} } @s)->can_read(0.005) or next;
        for my $s (@s) {
            next if $s->{done} || !grep { $_ == $s->{c} } @r;
            my $n = sysread($s->{c}, my $chunk, 65536);
            if (defined $n && $n == 0) { $s->{done} = time; next }
            $s->{all} .= $chunk // '';
            $s->{buf} .= $chunk // '';
            while ($s->{buf} =~ s/\A.*?data: ([^\n]*)\n//s) {
                my $e = eval { $J->decode($1) } or next;
                push @{ $s->{t} }, time if length($e->{choices}[0]{delta}{content} // '');
            }
        }
    }
}

sub in { my ($t, $a, $b) = @_; grep { $_ >= $a && $_ < $b } @$t }

sub log_lines {
    open my $fh, '<', "$dir/server.log" or return ();
    return map { my $l = eval { $J->decode($_) }; $l ? $l : () } <$fh>;
}

open my $save, '>&', \*STDERR or die;
open STDERR, '>', "$dir/server.log" or die;
my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--models-dir', $models,
    '--listen', $sock, '--ctx', 8192, '--log-level', 'debug', '--log-format', 'json', '--parallel', 2, '--models-max', 2;
open STDERR, '>&', $save or die;
die "cannot start the server: $!" unless $pid;
for (1 .. 600) { last if -S $sock; sleep 0.1 }
ok(-S $sock, 'the server listens') or BAIL_OUT('no server');

for my $id (qw(alpha beta)) {  # both loaded
    my $w = chat($id, 'Hi', 2);
    pump(time + 120, $w);
    like($w->{all}, qr{^HTTP/1\.1 200}, "$id answers");
}

my $essay = 'Write a very long, detailed essay (at least 3000 words) on the history of bread, with many sections.';
my @w = split ' ', 'The river carried silt from the mountains to the delta, where farmers planted rice in the flooded fields '
    . 'and traders loaded barges with grain, salt and cloth for the markets upstream.';
my $long = join(' ', map { $w[ $_ % @w ] } 0 .. 2999) . "\n\nSummarize the text above in one sentence.";

# alpha alone, then beta's long prompt beside it
my $a = chat('alpha', $essay, 4000);
pump(time + 2.5, $a);
my $t0 = time;
my $alone = in($a->{t}, $t0 - 1.5, $t0) / 1.5;
ok($alone > 20, sprintf('alpha streams alone (%.0f tok/s)', $alone));
my $b = chat('beta', $long, 8);
my $tb = time;
pump(time + 0.05, $a, $b) until $b->{done} || @{ $b->{t} } || time - $tb > 120;  # (to beta's first token)
my $tf = $b->{t}[0] // time;
like($b->{all}, qr{^HTTP/1\.1 200}, 'beta answers its long prompt');
my @during = in($a->{t}, $tb, $tf);
my $rate = @during / (($tf - $tb) || 1);
my $gap = 0;
for (1 .. $#during) { my $d = $during[$_] - $during[ $_ - 1 ]; $gap = $d if $d > $gap }
cmp_ok($rate, '>=', 0.25 * $alone, sprintf('alpha keeps streaming during beta\'s prefill (%.2f s): %.0f tok/s, %.0f alone', $tf - $tb,
                                           $rate, $alone));
cmp_ok($gap, '<', 0.5, sprintf('its longest pause %.3f s', $gap));
pump(time + 60, $b);
close $a->{c};

my @chunk = grep { ($_->{model} // '') eq 'beta' && ($_->{event} // '') eq 'chunk' } log_lines();
ok(@chunk, 'the log tells beta\'s prefill chunk while the device is shared')
    and like($chunk[-1]{msg}, qr/^prefill chunk \d+ while the device is shared \([\d.]+ ms a prompt token\)/, 'as such');

kill 'TERM', $pid;
close $srv;
is($?, 0, 'the server exits 0');

done_testing;
