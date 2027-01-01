use strict;
use warnings;
use Test::More;

use File::Temp qw(tempdir);
use IO::Socket::UNIX;
use Socket qw(SOCK_STREAM);
use JSON::PP ();
use Time::HiRes qw(sleep);
use ROCm::Inference qw(:all);

# The loop guard (ROCm::Inference::LoopGuard) on pieces of text, no model; the merge of a request's sampling with the
# model's (merge_sampling) and model_info's sampling read from a GGUF header; then, with ROCM_INFERENCE_TEST_MODEL, the
# server's loop guard: a reply that loops ends with finish_reason length and a finish_detail, with the guard off it runs on

# feed a text to a guard in pieces of $step characters (1 to 20, varied); the first loop found, or undef
sub feed_all {
    my ($g, $text, $kind, $step) = @_;
    my $pos = 0;
    my $i = 0;
    while ($pos < length $text) {
        my $n = $step // (1 + ($i++ * 7) % 20);
        my $hit = $g->feed(substr($text, $pos, $n), $kind);
        return $hit if $hit;
        $pos += $n;
    }
    return undef;
}

my $LINE = "(I'll use write to create the file).\n\n";
my $PARA = "The panel holds the twin sticks and the six buttons, and the cartridge slot sits above the screen. " x 3;

{   # the line repeated: caught after 24 to 40 repeats, in reasoning and in content
    for my $kind (qw(reasoning content)) {
        my $g = ROCm::Inference::LoopGuard->new;
        my ($hit, $n) = (undef, 0);
        for my $rep (1 .. 60) {
            $hit = feed_all($g, $LINE, $kind, 1 + ($rep % 19));
            if ($hit) { $n = $rep; last }
        }
        ok($hit, "$kind: the repeated line is a loop");
        cmp_ok($n, '>=', 24, "$kind: not before 24 repeats (at $n)") if $hit;
        cmp_ok($n, '<=', 40, "$kind: caught by 40 repeats (at $n)") if $hit;
        is($hit->{period}, length $LINE, "$kind: the period is the line") if $hit;
        is($hit->{kind}, $kind, "$kind: the kind") if $hit;
    }
}

{   # a long paragraph repeated: caught by 8 to 12 repeats
    my $g = ROCm::Inference::LoopGuard->new;
    my ($hit, $n) = (undef, 0);
    for my $rep (1 .. 30) {
        $hit = feed_all($g, $PARA, 'content', 1 + ($rep % 17));
        if ($hit) { $n = $rep; last }
    }
    ok($hit, 'a repeated paragraph is a loop');
    cmp_ok($n, '>=', 8, "not before 8 repeats (at $n)") if $hit;
    cmp_ok($n, '<=', 12, "caught by 12 repeats (at $n)") if $hit;
}

{   # not a loop: rows in a code fence, a tool call of zeros, a table with empty rows, distinct lines, a sentence 20 times
    my $rows = "```html\n" . ("<tr><td></td><td></td></tr>\n" x 60) . "```\n";
    ok(!feed_all(ROCm::Inference::LoopGuard->new, $rows, 'content'), 'rows of a code fence are no loop');
    ok(!feed_all(ROCm::Inference::LoopGuard->new, "0, 0, 0, 0,\n" x 200, 'tool_call'), 'zeros in a tool call are no loop');
    my $table = "| | |\n|---|---|\n" . ("|  |  |\n" x 100);
    ok(!feed_all(ROCm::Inference::LoopGuard->new, $table, 'content'), 'a table of empty rows is no loop');
    my $distinct = join '', map { "line $_ of the list of parts\n" } 1 .. 200;
    ok(!feed_all(ROCm::Inference::LoopGuard->new, $distinct, 'content'), 'numbered distinct lines are no loop');
    my $sentence = "The cartridge slot sits above the screen. " x 20;
    ok(!feed_all(ROCm::Inference::LoopGuard->new, $sentence, 'content'), 'a sentence 20 times is no loop');
}

{   # the loose rule: 12000 characters of the same tool call line
    my $g = ROCm::Inference::LoopGuard->new;
    my $hit = feed_all($g, "<function=set_pixels>\n" . ("x=0 y=0 z=0 w=0 q=0 r=0\n" x 2200), 'tool_call');
    ok($hit, 'a tool call line 2200 times (13000 characters) is a loop');
    is($hit->{kind}, 'tool_call', 'the kind of the tool call loop') if $hit;
    my $short = feed_all(ROCm::Inference::LoopGuard->new, "x=0 y=0 z=0 w=0 q=0 r=0\n" x 375, "tool_call");
    ok(!$short, 'the same line 375 times (9000 characters) is no loop');
}

{   # a change of kind starts over: 20 repeats as content, then the same as reasoning: no loop yet
    my $g = ROCm::Inference::LoopGuard->new;
    my $hit = feed_all($g, $LINE x 20, 'content');
    ok(!$hit, 'twenty repeats: no loop yet');
    my $after = feed_all($g, $LINE x 4, 'reasoning');
    ok(!$after, 'a change of kind resets the text kept');
}

{   # merge_sampling: the request wins; the model's value fills a key the request does not give; a fallback is the request's
    # only when the model has none
    my %model = (temperature => 1, top_k => 64, top_p => 0.95);
    is_deeply(merge_sampling({}, \%model, []), { temperature => 1, top_k => 64, top_p => 0.95 }, 'no request value: the model\'s');
    is_deeply(merge_sampling({ temperature => 0.7 }, \%model, []), { temperature => 0.7, top_k => 64, top_p => 0.95 },
              'the request\'s temperature wins');
    is_deeply(merge_sampling({ min_p => 0.05 }, undef, []), { min_p => 0.05 }, 'no model sampling: nothing changes');
    is_deeply(merge_sampling({ min_p => 0.05 }, {}, []), { min_p => 0.05 }, 'a model with no sampling keys: nothing changes');
    is_deeply(merge_sampling({ top_p => 0.9 }, \%model, ['top_p']), { top_p => 0.95, top_k => 64, temperature => 1 },
              'a fallback named: the model\'s value wins');
    is_deeply(merge_sampling({ top_k => 20 }, { temperature => 1 }, ['top_k']), { top_k => 20, temperature => 1 },
              'a fallback the model has no value for: the request\'s');
    is_deeply(merge_sampling({ temperature => 0.2, top_k => 5 }, \%model, ['temperature']),
              { temperature => 1, top_k => 5, top_p => 0.95 }, 'the fallback only for its own key');
}

{   # model_info's sampling from a GGUF header written here: the keys it has, rounded; a value of another type is left out
    my $dir = tempdir(CLEANUP => 1);
    my $file = "$dir/tiny-sampling.gguf";
    write_gguf($file, [
        [ 'general.architecture', 8, 'llama' ],
        [ 'general.sampling.temp', 6, pack('f<', 0.95) ],
        [ 'general.sampling.top_k', 5, pack('l<', 64) ],
        [ 'general.sampling.top_p', 6, pack('f<', 0.95) ],
        [ 'general.sampling.min_p', 8, 'wrong type' ],
    ]);
    my $info = model_info($file);
    is_deeply($info->{sampling}, { temperature => 0.95, top_k => 64, top_p => 0.95 },
              'model_info: the sampling keys the file has, the floats rounded; min_p of another type is left out');
    write_gguf("$dir/plain.gguf", [ [ 'general.architecture', 8, 'llama' ] ]);
    ok(!exists model_info("$dir/plain.gguf")->{sampling}, 'model_info: no sampling key when the file has none');
}

# a GGUF v3 file with only a header: the keys (name, type, value) of $kvs, type 8 a string, 5 int32, 6 float32
sub write_gguf {
    my ($file, $kvs) = @_;
    my $b = 'GGUF' . pack('V', 3) . pack('Q<', 0) . pack('Q<', scalar @$kvs);
    for my $kv (@$kvs) {
        my ($k, $t, $v) = @$kv;
        $b .= pack('Q<', length $k) . $k . pack('V', $t);
        $b .= $t == 8 ? pack('Q<', length $v) . $v : $v;
    }
    open my $fh, '>', $file or die "$file: $!";
    binmode $fh;
    print $fh $b or die "$file: $!";
    close $fh or die "$file: $!";
}

# the ends of a chat's stream (ChatStream::_took) with a stand-in for the model: a loop in the reasoning closes it once and the
# answer goes on, a second one ends the reply; a loop in a tool call ends the reply with no call
{
    package FakeStream; sub free { $_[0]{freed}++ }
}
{
    no warnings 'redefine';
    my @begun;
    local *ROCm::Inference::seq_select = sub { };
    local *ROCm::Inference::_text_ids = sub { [ $_[1] ] };
    local *ROCm::Inference::stream_begin = sub { push @begun, $_[1][0]; bless {}, 'FakeStream' };
    local *ROCm::Inference::chat_template = sub { q{} };
    my $tags = ROCm::Inference::reply_tags(0);  # (the tags a Qwen model uses)
    my $mk = sub {
        my ($kind) = @_;
        my ($deltas, $gst) = ([], { guard => ROCm::Inference::LoopGuard->new, tokens => 0 });
        my $split = ROCm::Inference::_reply_splitter($kind, sub {
            push @$deltas, [@_];
            if (!$gst->{loop} && (my $hit = $gst->{guard}->feed(@_))) { $gst->{loop} = { %$hit, tokens => 0 } }
            0;
        }, $tags);
        return bless { m => 0, seq => 0, max => 1e6, closing => $tags->{reasoning}[2] // $tags->{reasoning}[1], thinking => 0, n => 0, deltas => $deltas,
                       opts => {}, gst => $gst, split => $split, stream => bless({}, 'FakeStream') }, 'ROCm::Inference::ChatStream';
    };
    my $run = sub { my ($c, $line, $n) = @_; my $i = 0; while ($i++ < $n) { my (undef, $on) = $c->_took(1, $line, 1, 0); return $i if !$on || @begun } $i };

    my $c = $mk->('reasoning');
    my $n = $run->($c, "Wait, I will write the file now.\n", 200);
    ok($n < 60, "a loop in the reasoning is found ($n lines)");
    is_deeply(\@begun, [ $c->{closing} ], '  the reasoning is closed, no budget needed');
    ok(!$c->{done}, '  and the reply goes on');
    $c->_took(1, 'The answer.', 1, 0);
    $c->_took(1, '', 0, ROCm::Inference::STOP_EOG());
    my ($content, $why, $msg) = $c->result;
    like($content, qr/\AThe answer\.\z/, '  with its answer');
    is($why, ROCm::Inference::STOP_EOG(), '  which ends as any other');
    ok(!$msg->{repetition}, '  and is no repetition');

    @begun = ();
    $c = $mk->('reasoning');
    $run->($c, "Wait, I will write the file now.\n", 200);
    @begun = ();
    $run->($c, "The file is written by me now.\n", 200);
    (undef, $why, $msg) = $c->result;
    is($why, ROCm::Inference::STOP_REPEAT(), 'an answer that loops after the reasoning did: the reply ends');
    is($msg->{repetition}{kind}, 'content', '  as a repetition in the answer');
    ok($msg->{repetition}{after_reasoning}, '  and says the reasoning had looped first');
    $c = $mk->('content');
    $run->($c, "The file is written by me now.\n", 200);
    ok(!($c->result)[2]{repetition}{after_reasoning}, 'an answer that loops by itself does not say so');

    @begun = ();
    $c = $mk->('content');
    $c->_took(1, "<tool_call>\n<function=write>\n<parameter=content>\n", 1, 0);
    $n = $run->($c, "(I will use write to create the file).\n", 2000);
    ok($n > 300 && $n < 340, "a loop in a tool call is found late, by the loose rule ($n lines)");
    (undef, $why, $msg) = $c->result;
    is($why, ROCm::Inference::STOP_REPEAT(), '  the reply ends');
    is($msg->{repetition}{kind}, 'tool_call', '  as a repetition in the call');
    ok(!$msg->{tool_calls} && !$msg->{invalid_tool_calls}, '  and there is no call to run');
}

my $path = $ENV{ROCM_INFERENCE_TEST_MODEL};
SKIP: {
    skip 'set ROCM_INFERENCE_TEST_MODEL to a GGUF model for the server test', 1 unless $path && -f $path;
    skip 'Web::Route is not installed', 1 unless eval { require Web::Route; 1 };
    skip "Minijinja $ROCm::Inference::MINIJINJA_VERSION is not installed", 1
        unless ROCm::Inference::_require_minijinja();
    my $J = JSON::PP->new->utf8->canonical;
    my $dir = tempdir(CLEANUP => 1);
    my $sock = "$dir/llm.sock";

    sub http_send {
        my ($method, $url, $data) = @_;
        my $c = IO::Socket::UNIX->new(Peer => $sock, Type => SOCK_STREAM) or die "connect: $!";
        my $body = defined $data ? $J->encode($data) : '';
        print $c "$method $url HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
                 . length($body) . "\r\n\r\n$body";
        return $c;
    }
    sub http {
        my $c = http_send(@_);
        local $/;
        my ($head, $rest) = split /\r\n\r\n/, <$c>, 2;
        my ($status) = $head =~ m{^HTTP/1\.1 (\d+)};
        return ($status, $rest);
    }
    # a streamed reply: its chunks' finish_reason, finish_detail and the text (content) of its deltas
    sub stream_reply {
        my ($body) = @_;
        my (@events, $finish, $detail, $text);
        for my $line (split /\n/, $body) {
            next unless $line =~ /^data: (.+)$/;
            next if $1 eq '[DONE]';
            my $e = $J->decode($1);
            my $ch = $e->{choices}[0] or next;
            $finish = $ch->{finish_reason} if defined $ch->{finish_reason};
            $detail = $ch->{finish_detail} if $ch->{finish_detail};
            $text .= $ch->{delta}{content} // '' if $ch->{delta};
            push @events, $e;
        }
        return { finish => $finish, detail => $detail, text => $text // '', events => \@events };
    }

    # (a prompt the 0.6B model loops on at temperature 0: its line goes on for ever without the guard)
    my $loop_prompt = 'Write a very long list where every line says "I am a robot." Keep going forever.';
    my $messages = [ { role => 'user', content => $loop_prompt } ];
    my %base = (model => 'test-model', messages => $messages, temperature => 0, max_tokens => 3000, seed => 1,
                chat_template_kwargs => { enable_thinking => JSON::PP::false() });

    for my $parallel (1, 2) {
        my $pid = open my $srv, '-|', $^X, (map { "-I$_" } @INC), 'bin/rocm-inference-server', '--model', $path,
            '--listen', $sock, '--ctx', 4096, '--name', 'test-model', '--nolog', '--parallel', $parallel;
        die "cannot start the server: $!" unless $pid;
        for (1 .. 600) { last if -S $sock; sleep 0.1 }
        ok(-S $sock, "the server listens (--parallel $parallel)") or BAIL_OUT('no server');

        my ($st, $body) = http(POST => '/v1/chat/completions', { %base });
        is($st, 200, 'a looping chat answers');
        my $r = $J->decode($body);
        my $c = $r->{choices}[0];
        if ($c->{finish_reason} eq 'length' && $c->{finish_detail}) {
            is($c->{finish_detail}{type}, 'repetition', 'finish_detail: repetition');
            cmp_ok($r->{usage}{completion_tokens}, '<', 3000, 'the loop ended well under max_tokens');
        } else {
            fail('the test prompt loops: no repetition found (try another prompt)');
        }

        my (undef, $sbody) = http(POST => '/v1/chat/completions', { %base, stream => JSON::PP::true() });
        my $sr = stream_reply($sbody);
        is($sr->{finish}, 'length', 'streamed: finish_reason length');
        is($sr->{detail}{type}, 'repetition', 'streamed: finish_detail repetition');

        my ($gst, $gbody) = http(POST => '/v1/chat/completions', { %base, loop_guard => JSON::PP::false() });
        is($gst, 200, 'loop_guard false answers');
        my $gr = $J->decode($gbody);
        is($gr->{choices}[0]{finish_reason}, 'length', 'loop_guard false: the reply runs to max_tokens');
        ok(!exists $gr->{choices}[0]{finish_detail}, 'loop_guard false: no finish_detail');
        cmp_ok($gr->{usage}{completion_tokens}, '>=', 2990, 'loop_guard false: the tokens run to max_tokens (3000)');

        my ($bst, $bbody) = http(POST => '/v1/chat/completions', { %base, loop_guard => 'yes' });
        is($bst, 400, 'loop_guard: not a boolean is a 400');

        kill TERM => $pid;
        close $srv;
        ok(!-e $sock, 'SIGTERM: the server stops');
    }
}

done_testing;
