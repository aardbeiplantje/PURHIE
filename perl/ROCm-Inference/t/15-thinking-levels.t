use strict;
use warnings;
use Test::More;
use File::Basename qw(dirname);
use File::Spec;

use ROCm::Inference;

# The thinking levels of chat templates (ROCm::Inference::thinking_levels): which reasoning_effort each template
# knows, and the level of the template a request's level goes to. The templates of this repository (Qwen4, DeepSeek
# V4) and small ones with the level checks of the models' own (Qwen3.8's: xhigh, medium and low, any other refused;
# Qwen3's: none); then, when they are there, the templates in the GGUFs of the models directory.
plan skip_all => "Minijinja $ROCm::Inference::MINIJINJA_VERSION is not installed" unless ROCm::Inference::_require_minijinja();

my $dir = File::Spec->catdir(dirname(__FILE__), '..', 'lib', 'ROCm', 'Inference', 'Convert', 'templates');
sub file { my ($f) = @_; local (@ARGV, $/) = (File::Spec->catfile($dir, $f)); my $t = <>; utf8::decode($t); $t }

# a template's levels as the server finds them: a short chat with each level
sub levels_of {
    my ($tmpl) = @_;
    return ROCm::Inference::thinking_levels(sub {
        ROCm::Inference::_render_template($tmpl, { messages => [ { role => 'user', content => 'Hi.' } ],
            add_generation_prompt => 1, enable_thinking => 1, (defined $_[0] ? (reasoning_effort => $_[0]) : ()) });
    });
}
sub map_of { my ($l) = @_; $l ? join(' ', map { "$_:$l->{$_}" } @ROCm::Inference::THINKING_LEVELS) : 'none' }

is(map_of(levels_of(file('qwen4.jinja'))), 'low:low medium:high high:high xhigh:xhigh max:xhigh',
   "Qwen4's template: xhigh, high and low; medium is high (the higher of two as near), max is xhigh");

my $qwen38 = <<'EOT';
{%- if enable_thinking is undefined or enable_thinking is true %}
{%- set e = reasoning_effort|default('xhigh') %}
{%- if e not in ('xhigh', 'medium', 'low') %}{{- raise_exception('Unexpected reasoning effort ' ~ e) }}{%- endif %}
{%- if e == 'xhigh' %}{{- 'Reasoning effort is set to xhigh.\n' }}{%- elif e == 'low' %}{{- 'Reasoning effort is set to low.\n' }}{%- endif %}
{%- endif %}
{%- for m in messages %}{{- m.role ~ ': ' ~ m.content ~ '\n' }}{%- endfor %}
EOT
is(map_of(levels_of($qwen38)), 'low:low medium:medium high:xhigh xhigh:xhigh max:xhigh',
   "Qwen3.8's levels: xhigh, medium and low; high is xhigh (it refuses high)");

my $qwen3 = <<'EOT';
{%- for m in messages %}{{- '<|im_start|>' ~ m.role ~ '\n' ~ m.content ~ '<|im_end|>\n' }}{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}{%- endif %}
EOT
is(levels_of($qwen3), undef, "a template that reads no level (Qwen3's): none, thinking is on or off");

is(map_of(levels_of(file('deepseek-v4.jinja'))), 'low:low medium:medium high:high xhigh:xhigh max:max',
   "DeepSeek V4's template reads only max, and refuses no level: each goes as it is");

is(levels_of('{{ raise_exception("broken") }}'), undef, 'a template that does not render: none');
is(levels_of("{%- if reasoning_effort is defined %}{{ raise_exception('no') }}{%- endif %}hi"), undef,
   'a template that refuses every level: none');

# the models' own templates, when the GGUFs are in the models directory
my $models = $ENV{ROCM_INFERENCE_MODELS_DIR} // '/models';
my %want = (
    'qwen4-35b-a3b.gguf' => 'low:low medium:high high:high xhigh:xhigh max:xhigh',
    'Qwen3.8-27B-Q4_0_ROCMFP4_FAST.gguf' => 'low:low medium:medium high:xhigh xhigh:xhigh max:xhigh',
    'Qwen3.8-Flash-Next-Q4_0_ROCMFP4_FAST-PLE_Q8_0.gguf' => 'low:low medium:medium high:xhigh xhigh:xhigh max:xhigh',
    'Qwen3.6-35B-A3B-ROCMFP4.gguf' => 'none',
    'Qwen3.5-4B-ROCMFP4.gguf' => 'none',
    'Qwen3-0.6B-Q8_0.gguf' => 'none',
    'gemma-4-26B-A4B-it-Q4_0_ROCMFP4.gguf' => 'none',
);
SKIP: {
    my @there = grep { -f "$models/$_" } sort keys %want;
    skip "no chat GGUFs in $models (ROCM_INFERENCE_MODELS_DIR)", 1 unless @there;
    require ROCm::Inference::GGUF;
    for my $f (@there) {
        my ($tmpl) = map { $_->[2] } grep { $_->[0] eq 'tokenizer.chat_template' } @{ ROCm::Inference::GGUF::gguf_read("$models/$f")->{kv} };
        utf8::decode($tmpl) if defined $tmpl && !utf8::is_utf8($tmpl);
        is(defined $tmpl ? map_of(levels_of($tmpl)) : 'no template', $want{$f}, "$f: its template's levels");
    }
}

done_testing();
