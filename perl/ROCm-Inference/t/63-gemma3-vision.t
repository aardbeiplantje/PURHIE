use strict;
use warnings;
use Test::More;
use ROCm::Inference qw(:all);

# Gemma 3's vision tower (TranslateGemma's mmproj, rocm-convert --mmproj, arch gemma3_vision): vision_load gives a gemma3
# tower whose output is the model's width; a picture gives 256 soft tokens of it; the prompt's <start_of_image> becomes
# Gemma 3's processor's sequence (a blank line, the begin token, 256 image tokens, the end token, a blank line), and a chat
# with the picture of a sign answers with its translation. ROCM_INFERENCE_TEST_GEMMA3 (the model GGUF, NAME.mmproj.gguf
# beside it) and ROCM_INFERENCE_TEST_SIGN (a PNG of English text) to run.
my $model = $ENV{ROCM_INFERENCE_TEST_GEMMA3};
my $sign = $ENV{ROCM_INFERENCE_TEST_SIGN};
plan skip_all => 'set ROCM_INFERENCE_TEST_GEMMA3 (a Gemma 3 GGUF with NAME.mmproj.gguf beside it) and ROCM_INFERENCE_TEST_SIGN'
    unless $model && -f $model && $sign && -f $sign;
(my $mmproj = $model) =~ s/\.gguf\z/.mmproj.gguf/;
plan skip_all => "no $mmproj" unless -f $mmproj;

is(ROCm::Inference::gemma3_text("x\n\n\n<start_of_image>"), "x\n\n\n\n\n<start_of_image><end_of_image>\n\n",
   "the placeholder as the processor's sequence (the image tokens go between begin and end)");

my $v = vision_load($mmproj);
is($v->{kind}, 'gemma3', 'a Gemma 3 tower');
is($v->gemma3_n_soft, 256, '256 soft tokens a picture');
open my $fh, '<:raw', $sign or die "$sign: $!";
my $bytes = do { local $/; <$fh> };
close $fh or die "$sign: $!";
my $feat = $v->gemma3_encode($bytes);
is(length $feat, 256 * $v->n_out * 4, 'the soft tokens: 256 rows of the projection width');
my @f = unpack 'f<*', substr($feat, 0, 4 * 64);
ok(!grep({ $_ != $_ } @f) && grep({ $_ != 0 } @f), 'finite values, not all zero');

my $m = load_model($model);
is($v->n_out, hidden_size($m), "the tower's output is the model's width");
kv_cache_init($m, 2048);
my $msg = [{ role => 'user', content => [{ type => 'image', source_lang_code => 'en', target_lang_code => 'nl' }] }];
my $text = chat_render($m, $msg);
like($text, qr/<start_of_image>/, 'the template writes the placeholder');
my $ids = image_prompt($m, $v, tokenize($m, ROCm::Inference::image_text($v, $text)), [$bytes]);
my ($pad) = @{ ROCm::Inference::_text_ids($m, '<image_soft_token>') };
is(scalar(grep { $_ == $pad } @$ids), 256, 'the prompt holds 256 image tokens');
my $reply = ROCm::Inference::chat($m, $msg, { images => [$bytes], vision => $v, max_new_tokens => 64, temperature => 0 });
diag("reply: $reply");
ok(length $reply && $reply !~ /<start_of_image>|<image_soft_token>/, 'a reply about the picture');
done_testing;
