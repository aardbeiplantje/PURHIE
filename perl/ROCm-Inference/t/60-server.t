use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use Time::HiRes qw(sleep);

# bin/rocm-inference-server on a unix socket: models, a plain and a streamed chat, a tool call round trip; all once
# as is and once with --parallel 2 (conversations at once), where two chats at once answer as each alone
my $path = $ENV{ROCM_INFERENCE_TEST_MODEL};
plan skip_all => 'set ROCM_INFERENCE_TEST_MODEL to a GGUF model to run' unless $path && -f $path;
plan skip_all => 'Web::Route is not installed' unless eval { require Web::Route; 1 };
require ROCm::Inference;
plan skip_all => "Minijinja $ROCm::Inference::MINIJINJA_VERSION is not installed"
    unless ROCm::Inference::_require_minijinja();

# the model in this process: the chat format's reasoning check, and the tokens the raw completions are sent as
my $lm = ROCm::Inference::load_model($path);
# does the chat format have reasoning (Llama 3's has none)?
my $thinks = do { my $t = ROCm::Inference::chat_template($lm) // '';
                  index($t, '<|start_header_id|>') < 0 };
my $dir = tempdir(CLEANUP => 1);
my $sock = "$dir/llm.sock";
my $J = JSON::PP->new->utf8->canonical;

# a request sent; its response read by http_read
sub http_send {
    my ($method, $url, $data) = @_;
    my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
    my $body = defined $data ? $J->encode($data) : '';
    print $c "$method $url HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
             . length($body) . "\r\n\r\n$body";
    return $c;
}

sub http_read {
    my ($c) = @_;
    local $/;
    my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
    my ($status) = $head =~ m{^HTTP/1\.1 (\d+)};
    return ($status, $rest, $head);
}

sub http { http_read(http_send(@_)) }

for my $parallel (1, 2) {
    note("--parallel $parallel");
    my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--model', $path,
        '--listen', $sock, '--ctx', 4096, '--name', 'test-model', '--nolog', '--parallel', $parallel;
    die "cannot start the server: $!" unless $pid;
    for (1 .. 600) { last if -S $sock; sleep 0.1 }
    ok(-S $sock, 'the server listens') or BAIL_OUT('no server');
    server_tests($parallel);
    kill TERM => $pid;
    close $srv;
    ok(!-e $sock, 'SIGTERM: the server stops and removes its socket');
}

sub server_tests {
my ($parallel) = @_;

my ($st, $body) = http(GET => '/v1/models');
is($st, 200, 'GET /v1/models');
is($J->decode($body)->{data}[0]{id}, 'test-model', 'the model id');
# the limits a chat model's requests are checked against, and the server's version: what a client checks before it relies on
is_deeply($J->decode($body)->{data}[0]{limits}, {logprobs_max => 5, prompts_max => 20}, 'a chat model lists its limits');
my ($vst, $vbody) = http(GET => '/v1/version');
is($vst, 200, 'GET /v1/version');
my $ver = $J->decode($vbody);
is($ver->{object}, 'version', 'the version object');
is($ver->{api}, 1, 'the API version');
is(ref $ver->{build}, 'HASH', 'the build');
ok((grep { $_ eq 'chat' } @{ $ver->{kinds} }), 'the kinds of model: chat');
my ($mst, $mtxt) = http(GET => '/metrics');
is($mst, 200, 'GET /metrics');
like($mtxt, qr/^# TYPE inference_requests_total counter$/m, 'the counters in Prometheus text');
my ($sst, $sbody) = http(GET => '/v1/status');
is($sst, 200, 'GET /v1/status');
is($J->decode($sbody)->{object}, 'status', 'the status object');
ok($ver->{features}{logprobs} && $ver->{features}{raw_completions}, 'the features of this build');

my %q = (temperature => 0, chat_template_kwargs => { enable_thinking => JSON::PP::false });
($st, $body) = http(POST => '/v1/chat/completions', { %q, max_tokens => 48,
    messages => [ { role => 'user', content => 'Name three primary colors.' } ] });
my $r = $J->decode($body);
is($st, 200, 'chat');
like($r->{choices}[0]{message}{content}, qr/red|blue|yellow/i, 'the answer');
ok($r->{usage}{prompt_tokens} > 0 && $r->{usage}{completion_tokens} > 0, 'usage');

# raw completions: the prompt as it is, plain text back
{
    ($st, $body) = http(POST => '/v1/completions', { temperature => 0, max_tokens => 8, prompt => 'The capital of France is' });
    my $c = $J->decode($body);
    is($st, 200, 'raw completions');
    is($c->{object}, 'text_completion', 'a text completion');
    like($c->{choices}[0]{text}, qr/Paris/, 'the text continues the prompt');
    is($c->{usage}{completion_tokens}, 8, 'its usage');
    ok($c->{timings} && $c->{timings}{predicted_n} == 8 && $c->{timings}{prompt_n} == $c->{usage}{prompt_tokens}
       && $c->{timings}{ttft_ms} > 0, 'its timings: the prompt, the reply, the first token');
    is($c->{choices}[0]{finish_reason}, 'length', 'its finish_reason');
    # the prompt as an array: a choice per text (each as it is alone), the usage of all; token ids as one prompt, and arrays
    # of them. With --parallel 2 a request is one prompt. Other arrays are refused.
    my @texts = ('The capital of France is', 'One, two,');
    if ($parallel == 1) {
        my @alone = map { $J->decode((http(POST => '/v1/completions', { temperature => 0, max_tokens => 8, prompt => $_ }))[1]) } @texts;
        ($st, $body) = http(POST => '/v1/completions', { temperature => 0, max_tokens => 8, prompt => \@texts });
        my $c = $J->decode($body);
        is($st, 200, 'an array of prompts');
        is_deeply([ map { $_->{index} } @{ $c->{choices} } ], [ 0, 1 ], 'one choice per prompt');
        is_deeply([ map { $_->{text} } @{ $c->{choices} } ], [ map { $_->{choices}[0]{text} } @alone ], 'each as it is alone');
        my ($pt, $ct) = (0, 0);
        for my $a (@alone) { $pt += $a->{usage}{prompt_tokens}; $ct += $a->{usage}{completion_tokens} }
        is_deeply($c->{usage}, { prompt_tokens => $pt, completion_tokens => $ct, total_tokens => $pt + $ct }, 'the usage of all');
        my @ids = map { ROCm::Inference::tokenize($lm, $_) } @texts;
        ($st, $body) = http(POST => '/v1/completions', { temperature => 0, max_tokens => 8, prompt => $ids[0] });
        is($st, 200, 'token ids as one prompt');
        is($J->decode($body)->{choices}[0]{text}, $alone[0]{choices}[0]{text}, 'the text of the same tokens');
        ($st, $body) = http(POST => '/v1/completions', { temperature => 0, max_tokens => 8, prompt => \@ids });
        is_deeply([ map { $_->{text} } @{ $J->decode($body)->{choices} } ], [ map { $_->{choices}[0]{text} } @alone ],
                  'arrays of token ids: a choice each');
        for my $bad ([ 'a', 1 ], [ {} ], [ [] ], [ -1 ], [ 1.5 ], [ 'a', undef ], [ [ 1 ], 2 ], [ map { 'x' } 1 .. 21 ]) {
            ($st) = http(POST => '/v1/completions', { max_tokens => 1, prompt => $bad });
            is($st, 400, 'a prompt that is neither texts nor token ids is refused');
        }
    } else {
        ($st) = http(POST => '/v1/completions', { max_tokens => 4, prompt => \@texts });
        is($st, 400, 'several prompts are refused with --parallel 2');
    }

    # logprobs (0 to 5): each token's log-probability and its most probable alternatives, in OpenAI's legacy shape. Greedy:
    # the chosen token is the most probable one. The text is the same as without them.
    ($st, $body) = http(POST => '/v1/completions', { temperature => 0, max_tokens => 4, logprobs => 2,
                                                     prompt => 'The capital of France is' });
    my $lc = $J->decode($body);
    is($st, 200, 'logprobs');
    my $lp = $lc->{choices}[0]{logprobs};
    is_deeply([ sort keys %$lp ], [ qw(text_offset token_logprobs tokens top_logprobs) ], 'the legacy shape');
    is(scalar @{ $lp->{tokens} }, 4, 'an entry a token');
    is(join('', @{ $lp->{tokens} }), $lc->{choices}[0]{text}, 'the tokens are the text');
    my ($off, @want_off) = (0);
    for my $t (@{ $lp->{tokens} }) { push @want_off, $off; $off += length $t }
    is_deeply($lp->{text_offset}, \@want_off, 'the character offsets of the tokens');
    ok(!grep({ $_ > 0 } @{ $lp->{token_logprobs} }) && @{ $lp->{token_logprobs} } == 4, 'log-probabilities');
    my $greedy = 1;
    for my $i (0 .. 3) {
        my $top = $lp->{top_logprobs}[$i];
        my ($best) = sort { $b <=> $a } values %$top;
        $greedy = 0 unless @{ [ keys %$top ] } == 2 && abs($best - $lp->{token_logprobs}[$i]) < 1e-3
                        && exists $top->{ $lp->{tokens}[$i] };
    }
    ok($greedy, 'greedy: each token is the most probable alternative, and two are kept');
    ($st, $body) = http(POST => '/v1/completions', { temperature => 0, max_tokens => 2, logprobs => 0, prompt => 'One, two,' });
    my $l0 = $J->decode($body)->{choices}[0]{logprobs};
    is(scalar keys %{ $l0->{top_logprobs}[0] }, 0, 'logprobs 0: no alternatives');
    ok(defined $l0->{token_logprobs}[0], 'but the token log-probability');
    ($st, $body) = http(POST => '/v1/completions', { temperature => 0, max_tokens => 4, logprobs => 2, stream => JSON::PP::true,
                                                     prompt => 'The capital of France is' });
    my @events = map { /^data: (.*)/ ? $1 : () } split /\n\n/, $body;
    my @chunks = map { $J->decode($_) } grep { $_ ne '[DONE]' } @events;
    is_deeply([ map { @{ $_->{choices}[0]{logprobs}{tokens} } } grep { $_->{choices}[0]{logprobs} } @chunks ], $lp->{tokens},
              'a stream: each chunk carries its token');
    is_deeply([ map { $_->{choices}[0]{text} } grep { $_->{choices}[0]{logprobs} } @chunks ], $lp->{tokens},
              'a stream: its text is the tokens');
    ($st, $body) = http(POST => '/v1/completions', { max_tokens => 1, logprobs => 6, prompt => 'a' });
    is($st, 400, 'logprobs above 5 are refused');
    my $rhead;
    ($st, $body, $rhead) = http(POST => '/v1/completions', { temperature => 0, max_tokens => 4, stream => JSON::PP::true,
        prompt => 'One, two,', stream_options => { include_usage => JSON::PP::true } });
    like($rhead, qr{Content-Type: text/event-stream}, 'a raw event stream');
    my @rev = map { /^data: (.*)/ ? $1 : () } split /\n\n/, $body;
    is($rev[-1], '[DONE]', 'the raw stream ends with [DONE]');
    my @rc = map { $J->decode($_) } @rev[ 0 .. $#rev - 1 ];
    my $text = join '', map { $_->{choices}[0] ? $_->{choices}[0]{text} // '' : '' } @rc;
    like($text, qr/three/i, "the raw stream's text: $text");
    is((grep { $_->{usage} } @rc)[0]{usage}{completion_tokens}, 4, 'its usage chunk');
}

my $head;
($st, $body, $head) = http(POST => '/v1/chat/completions', { temperature => 0, max_tokens => 200, stream => JSON::PP::true,
    max_thinking_tokens => 16, stream_options => { include_usage => JSON::PP::true },
    chat_template_kwargs => { enable_thinking => JSON::PP::true },
    messages => [ { role => 'user', content => 'Is 91 prime? One sentence.' } ] });
like($head, qr{Content-Type: text/event-stream}, 'an event stream');
my @ev = map { /^data: (.*)/ ? $1 : () } split /\n\n/, $body;
is($ev[-1], '[DONE]', 'it ends with [DONE]');
my @chunks = map { $J->decode($_) } @ev[ 0 .. $#ev - 1 ];
my ($reasoning, $content, $finish, $usage) = ('', '');
for (@chunks) {
    $usage = $_->{usage} if $_->{usage};
    my $c = $_->{choices}[0] or next;
    $reasoning .= $c->{delta}{reasoning_content} // '';
    $content .= $c->{delta}{content} // '';
    $finish = $c->{finish_reason} if $c->{finish_reason};
}
ok(!$thinks || length $reasoning, $thinks ? 'reasoning deltas' : 'no reasoning in this chat format');
like($content, qr/7|13|not|prime/i, "content deltas: $content");  # (a small model answers wrong; it answers)
is($finish, 'stop', 'finish_reason');
ok($usage && $usage->{completion_tokens} > 0, 'a usage chunk');

my @tools = ({ type => 'function', function => { name => 'get_weather', description => 'Current weather for a city',
    parameters => { type => 'object', properties => { city => { type => 'string' } }, required => ['city'] } } });
my @msgs = ({ role => 'user', content => 'What is the weather in Ghent right now?' });
($st, $body) = http(POST => '/v1/chat/completions', { temperature => 0, max_tokens => 300, tools => \@tools, messages => \@msgs });
$r = $J->decode($body);
is($r->{choices}[0]{finish_reason}, 'tool_calls', 'finish_reason tool_calls');
my $call = $r->{choices}[0]{message}{tool_calls}[0];
is($call->{function}{name}, 'get_weather', 'the tool');
like($J->decode($call->{function}{arguments})->{city}, qr/Gh?ent/i, 'arguments as a JSON string');
push @msgs, $r->{choices}[0]{message},
    { role => 'tool', tool_call_id => $call->{id}, content => '{"temperature_c": 14, "sky": "light rain"}' };
($st, $body) = http(POST => '/v1/chat/completions', { temperature => 0, max_tokens => 300, tools => \@tools, messages => \@msgs });
like($J->decode($body)->{choices}[0]{message}{content}, qr/14/, "the answer uses the tool's result");

($st, $body) = http(POST => '/v1/chat/completions', { messages => [] });
is($st, 400, 'a bad request: 400');
like($J->decode($body)->{error}{message}, qr/messages/, 'with an OpenAI-style error');

return if $parallel < 2;
# two chats at once (one streamed): each answers as alone
my @q = map { { %q, max_tokens => 40, messages => [ { role => 'user', content => $_ } ] } }
    'What is 7 times 8? Answer with the number.', 'Name a large animal that lives in the sea.';
my @alone = map { $J->decode((http(POST => '/v1/chat/completions', $_))[1])->{choices}[0]{message}{content} } @q;
my @c = (http_send(POST => '/v1/chat/completions', $q[0]),
         http_send(POST => '/v1/chat/completions', { %{ $q[1] }, stream => JSON::PP::true }));
my @r = map { [ http_read($_) ] } @c;
is($J->decode($r[0][1])->{choices}[0]{message}{content}, $alone[0], "at once: chat 0 as alone: $alone[0]");
my $streamed = join '', map { /^data: (\{.*)/ ? $J->decode($1)->{choices}[0]{delta}{content} // '' : '' }
    split /\n\n/, $r[1][1];
is($streamed, $alone[1], "at once: chat 1 (streamed) as alone: $alone[1]");

# a client that leaves frees its sequence: two more conversations still run
my $gone = http_send(POST => '/v1/chat/completions', { %{ $q[0] }, max_tokens => 4000, stream => JSON::PP::true });
sleep 0.5;
close $gone;
@c = map { http_send(POST => '/v1/chat/completions', $_) } @q;
is($J->decode((http_read($_))[1])->{choices}[0]{message}{content}, $alone[$_ == $c[0] ? 0 : 1], 'after a client left')
    for @c;
}

done_testing;
