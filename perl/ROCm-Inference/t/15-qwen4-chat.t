use strict;
use warnings;
use utf8;
use Test::More;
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
my $cases = do { local (@ARGV, $/) = ($cases_path); my $j = <>; JSON::PP->new->utf8->decode($j) };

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

# the converter gives the GGUF this template (Qwen4 has no template of its own)
require ROCm::Inference::Convert;
my $from_class = ROCm::Inference::Convert::Qwen4Exp::default_chat_template();
my $from_file = do { local (@ARGV, $/) = ($tmpl_path); my $t = <>; utf8::decode($t); $t };
is($from_class, $from_file, 'the Qwen4 converter writes this template');

done_testing();
