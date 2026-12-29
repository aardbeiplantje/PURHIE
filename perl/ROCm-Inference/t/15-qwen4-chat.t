use strict;
use warnings;
use utf8;
use Test::More;
use Time::HiRes ();
use File::Basename qw(dirname);
use File::Spec;
use JSON::PP;

use ROCm::Inference;

# The Qwen4 chat template (lib/ROCm/Inference/Convert/templates/qwen4.jinja) against the checkpoint encoder's output
# (resources/qwen4-chat.json, from tools/qwen4_chat_oracle.py): the same conversations, rendered by the engine's own
# renderer (Python methods, Python-style tojson, raise_exception).
plan skip_all => "Minijinja $ROCm::Inference::MINIJINJA_VERSION is not installed" unless ROCm::Inference::_require_minijinja();
binmode Test::More->builder->$_, ':encoding(UTF-8)' for qw(output failure_output todo_output);

my $here = dirname(__FILE__);
my $tmpl_path = File::Spec->catfile($here, '..', 'lib', 'ROCm', 'Inference', 'Convert', 'templates', 'qwen4.jinja');
my $cases_path = File::Spec->catfile($here, 'resources', 'qwen4-chat.json');
my $tmpl = do { local (@ARGV, $/) = ($tmpl_path); my $t = <>; utf8::decode($t); $t };
my $cases = do { local (@ARGV, $/) = ($cases_path); my $j = <>; utf8::decode($j); ROCm::Inference::json_ordered($j) };

# the server's reading of a request's tool call arguments: a JSON string is parsed, keeping the object's key order
sub as_server {
    my ($messages) = @_;
    for my $m (@$messages) {
        next unless ref $m->{tool_calls} eq 'ARRAY';
        for my $tc (@{ $m->{tool_calls} }) {
            my $f = $tc->{function} // next;
            next if ref $f->{arguments} || !defined $f->{arguments} || $f->{arguments} eq '';
            $f->{arguments} = eval { ROCm::Inference::json_ordered($f->{arguments}) } // $f->{arguments};
        }
    }
    return $messages;
}
as_server($_->{messages}) for @$cases;

sub render {
    my ($c) = @_;
    my %ctx = (messages => $c->{messages}, add_generation_prompt => $c->{gen} ? 1 : 0);
    $ctx{tools} = $c->{tools} if defined $c->{tools};
    $ctx{enable_thinking} = $c->{enable_thinking} ? 1 : 0 if defined $c->{enable_thinking};
    $ctx{reasoning_effort} = $c->{reasoning_effort} if defined $c->{reasoning_effort};
    return ROCm::Inference::_render_template($tmpl, \%ctx);
}

for my $c (@$cases) {
    is(render($c), $c->{expected}, "encoder rendering: $c->{name}");
}

# the template refuses what the encoder refuses
sub refuses {
    my ($messages, $what, %opt) = @_;
    my $c = { messages => $messages, gen => 1, %opt };
    my $got = eval { render($c) };
    ok(!defined $got && $@, "refused: $what");
}
refuses([{ role => 'function', content => 'x' }], 'an unsupported role');
refuses([{ role => 'user', content => [{ type => 'file', file => 'x' }] }], 'an unsupported content part');
refuses([{ role => 'assistant', content => 'x', tool_calls => [{ function => { name => 'f', arguments => '{"a": 1}' } }] }],
        'tool arguments that are a string (the server parses them)');
refuses([{ role => 'user', content => 'x' }], 'an unknown reasoning_effort', reasoning_effort => 'max');
refuses([{ role => 'assistant', content => '', tool_calls => [{ function => { name => 'f', arguments => 5 } }] }],
        'tool arguments that are a number');
refuses([{ role => 'assistant', content => '', tool_calls => [{ function => { name => 'f', arguments => [1] } }] }],
        'a list of tool arguments with an element that is not an object');

# key order: a client's objects keep their keys' order through json_ordered, tojson and items; a Perl object sorts
my $o = ROCm::Inference::json_ordered('{"b": 1, "a": {"d": [{"z": 0, "y": 1}], "c": "Zürich"}, "b": 2}');
is(ROCm::Inference::_py_tojson($o), '{"b": 2, "a": {"d": [{"z": 0, "y": 1}], "c": "Zürich"}}',
   'tojson keeps the order (a repeated key keeps its first place and its last value)');
is(join(',', map { $_->[0] } @{ ROCm::Inference::_py_items($o) }), 'b,a', 'items keeps the order');
is(ROCm::Inference::_py_tojson({ b => 1, a => 2 }), '{"a": 2, "b": 1}', 'an object built in Perl has its keys sorted');
ok(!eval { ROCm::Inference::json_ordered('{"a" 1}'); 1 }, 'json_ordered refuses malformed text');
# its strings are those JSON::PP reads: plain ones (taken as they are) and escaped ones; a raw control character is refused
for my $t ('""', '"plain / text"', '"Zürich €"', '"a\\"b"', '"a\\\\"', '"\\u00e9\\n\\/"', '"\\ud83d\\ude00"', "\"del\x7f\"") {
    is(ROCm::Inference::json_ordered($t), JSON::PP->new->allow_nonref->decode($t), "the string $t") ;
}
ok(!eval { ROCm::Inference::json_ordered("\"a\nb\""); 1 }, 'a string with a raw newline is refused');
{
    my $t0 = Time::HiRes::time();
    is(length ROCm::Inference::json_ordered('["' . 'QUJD' x 750_000 . '"]')->[0], 3_000_000, 'a string of 3 MB (a picture in base64)');
    cmp_ok(Time::HiRes::time() - $t0, '<', 0.5, 'is read at once');
}

# the converter gives the GGUF this template (Qwen4 has no template of its own)
require ROCm::Inference::Convert;
my $from_class = ROCm::Inference::Convert::Qwen4Exp::default_chat_template();
my $from_file = do { local (@ARGV, $/) = ($tmpl_path); my $t = <>; utf8::decode($t); $t };
is($from_class, $from_file, 'the Qwen4 converter writes this template');

done_testing();
