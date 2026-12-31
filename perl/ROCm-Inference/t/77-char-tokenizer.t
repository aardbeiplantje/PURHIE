use strict;
use warnings;
use Test::More;

use File::Spec;
use File::Temp qw(tempdir);
use FindBin qw($Bin);
use JSON::PP ();
use ROCm::Inference::Convert ();

# The character vocabulary (tokenizer.ggml.model "char", Surya's tokenizer.json: WordLevel, one token per code point, the
# added tokens split out as Hugging Face splits them). Two parts: the converter writes such a vocabulary (no model needed),
# and the engine's tokenizer gives the ids Hugging Face's tokenizers gives for the reference strings of
# t/resources/surya-char-ref.tsv (build/tokenizer_gguf_verify on the converted GGUF: ROCM_INFERENCE_TEST_SURYA=<gguf>).

my $J = JSON::PP->new->utf8->canonical;

# 1. a tiny checkpoint's tokenizer.json, converted to the vocabulary's key-values
my $dir = tempdir(CLEANUP => 1);
my $tj = {
    version => '1.0', normalizer => undef,
    added_tokens => [
        {id => 3, content => '<|x|>', special => JSON::PP::true},
        {id => 4, content => 'ab', special => JSON::PP::false},
    ],
    pre_tokenizer => {type => 'Split', pattern => {Regex => '[\s\S]'}, behavior => 'Isolated', invert => JSON::PP::false},
    decoder => {type => 'Fuse'},
    model => {type => 'WordLevel', vocab => {a => 0, b => 1, '<unk>' => 2}, unk_token => '<unk>'},
};
open my $fh, '>', File::Spec->catfile($dir, 'tokenizer.json') or die "tokenizer.json: $!";
print $fh $J->encode($tj);
close $fh;
# (the fields open_model sets; the checkpoint's tensors are not needed for its vocabulary)
sub converter {
    my ($cfg) = @_;
    my %hp = %$cfg;
    return bless {dir => $dir, config => $cfg, hp => \%hp, hf_arch => 'Qwen3_5ForCausalLM', kv => [], kv_at => {}, opt => {}},
        'ROCm::Inference::Convert::Qwen35';
}
my $cfg = {architectures => ['Qwen3_5ForConditionalGeneration'], vocab_size => 5, eos_token_id => 3};
my $c = converter($cfg);
ok($c->is_char_vocab, 'a WordLevel with the Split [\s\S] pre-tokenizer is a character vocabulary');
$c->vocab;
my %kv = map { $_->[0] => $_->[2] } grep { ref $_ eq 'ARRAY' } @{$c->{kv}};
is($kv{'tokenizer.ggml.model'}, 'char', 'the model is char');
is_deeply($kv{'tokenizer.ggml.tokens'}[1], ['a', 'b', '<unk>', '<|x|>', 'ab'], 'the tokens by id, raw');
is_deeply($kv{'tokenizer.ggml.token_type'}[1], [1, 1, 1, 3, 4], 'types: normal, normal, normal, control, user defined');
is($kv{'tokenizer.ggml.unknown_token_id'}, 2, 'the unknown token id');
ok(!exists $kv{'tokenizer.ggml.merges'}, 'no merges');

# a Split with another pattern, or a normalizer, is not a character vocabulary (refused)
my $other = {%$tj, pre_tokenizer => {type => 'Split', pattern => {Regex => '\s+'}, behavior => 'Isolated'}};
open $fh, '>', File::Spec->catfile($dir, 'tokenizer.json') or die;
print $fh $J->encode($other);
close $fh;
my $o = converter($cfg);
ok(!$o->is_char_vocab, 'another pre-tokenizer is not a character vocabulary');

# 2. the engine's tokenizer against the reference ids (the converted GGUF)
my $tool = File::Spec->catfile($Bin, '..', '..', '..', 'build', 'tokenizer_gguf_verify');
my $gguf = $ENV{ROCM_INFERENCE_TEST_SURYA};
my $ref = File::Spec->catfile($Bin, 'resources', 'surya-char-ref.tsv');
SKIP: {
    skip 'set ROCM_INFERENCE_TEST_SURYA=<surya-ocr-2.5.gguf> (the converted Surya checkpoint)', 1 unless $gguf;
    skip "$tool is not built (make build/tokenizer_gguf_verify)", 1 unless -x $tool;
    my $out = `$tool \Q$gguf\E \Q$ref\E 2>&1`;
    my $rc = $? >> 8;
    is($rc, 0, 'the character tokenizer matches the reference ids and round-trips') or diag $out;
}

done_testing;
