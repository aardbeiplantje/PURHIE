use strict;
use warnings;
use Test::More;
use File::Temp qw(tempdir);

use ROCm::Inference qw(:all);

# A chat with pictures reuses its prefix as a text chat does (inference_prompt_keys): the next turn, the block store, another
# picture of the same size, a prompt in chunks, a cancelled prompt, a text chat after it. Each against the same prompt
# prefilled whole. Needs a GPU, a model with its vision tower: ROCM_INFERENCE_TEST_MODEL, ROCM_INFERENCE_TEST_MMPROJ
my ($path, $mmproj) = @ENV{qw(ROCM_INFERENCE_TEST_MODEL ROCM_INFERENCE_TEST_MMPROJ)};
plan skip_all => 'set ROCM_INFERENCE_TEST_MODEL and ROCM_INFERENCE_TEST_MMPROJ to run' unless $path && -f $path && $mmproj && -f $mmproj;
plan skip_all => 'the Minijinja module is not installed' unless ROCm::Inference::_require_minijinja();
my $dir = tempdir('rocm-inference-images-XXXXXX', DIR => (-d '/dev/shm' ? '/dev/shm' : undef), CLEANUP => 1);

# two pictures of one size, a coloured half each (a PNG with stored, uncompressed data: no module needed)
sub crc32 {
    my ($d) = @_;
    my $c = 0xffffffff;
    our @T;
    @T = map { my $x = $_; $x = $x & 1 ? 0xedb88320 ^ ($x >> 1) : $x >> 1 for 1 .. 8; $x } 0 .. 255 unless @T;
    $c = $T[($c ^ $_) & 255] ^ ($c >> 8) for unpack 'C*', $d;
    return $c ^ 0xffffffff;
}
sub png {
    my ($w, $h, @rgb) = @_;
    my $raw = join '', map { my $y = $_; "\0" . (pack('C3', $y < $h / 2 ? @rgb : (255, 255, 255)) x $w) } 0 .. $h - 1;
    my ($a, $b) = (1, 0);
    for (unpack 'C*', $raw) { $a = ($a + $_) % 65521; $b = ($b + $a) % 65521 }
    my @parts = unpack '(a65000)*', $raw;
    my $z = "\x78\x01" . join('', map { pack('Cvv', $_ == $#parts ? 1 : 0, length $parts[$_], 0xffff ^ length $parts[$_]) . $parts[$_] } 0 .. $#parts)
          . pack('N', ($b << 16) | $a);
    my $chunk = sub { my ($t, $d) = @_; return pack('N', length $d) . $t . $d . pack('N', crc32($t . $d)) };
    return "\x89PNG\r\n\x1a\n" . $chunk->('IHDR', pack('NNC5', $w, $h, 8, 2, 0, 0, 0)) . $chunk->('IDAT', $z) . $chunk->('IEND', '');
}
my ($red, $blue) = (png(256, 192, 220, 20, 20), png(256, 192, 20, 20, 220));

my $m = load_model($path);
set_swa_ring($m, 0);  # (as t/30-store.t: a store needs every layer's whole history)
kv_cache_init($m, 4096);
my $v = vision_load($mmproj);
# (TranslateGemma's own template takes its translation items alone: plain Gemma turns, as the server gives it)
my $turns = q({{ bos_token }}{% for m in messages %}<start_of_turn>{{ 'model' if m.role == 'assistant' else 'user' }}
{% if m.content is string %}{{ m.content }}{% else %}{% for c in m.content %}{{ '<start_of_image>' if c.type == 'image' else c.text }}{% endfor %}{% endif %}<end_of_turn>
{% endfor %}{% if add_generation_prompt %}<start_of_turn>model
{% endif %});
my $long = join ' ', map { "Rule $_: answer in plain words and name every colour that you see." } 1 .. 40;
my @img = ({ type => 'image' }, { type => 'text', text => 'What colour is the top half of this picture? One sentence.' });
my @one = ({ role => 'user', content => [ { type => 'text', text => $long }, @img ] });
my %o = (temperature => 0, max_new_tokens => 24, vision => $v, vars => { enable_thinking => 0, $v->{kind} eq 'gemma3' ? (template => $turns) : () });

# a chat's reply, what it reused and prefilled, and the pictures the tower read
sub ask {
    my ($messages, $images, %x) = @_;
    my ($text, undef, $msg) = chat($m, $messages, { %o, @$images ? (images => $images) : (), %x });
    return { text => $text, msg => $msg, stats => [ last_prompt_stats($m) ], read => $ROCm::Inference::LAST_IMAGES[0] };
}
# the same from an empty sequence, with nothing reused (no store open)
sub fresh { ROCm::Inference::reset($m); return ask(@_) }

my $r1 = fresh(\@one, [ $red ]);
is($r1->{stats}[0], 0, "the first turn is prefilled whole ($r1->{stats}[1] tokens): $r1->{text}");
is($r1->{read}, 1, 'the tower read the picture');
# (Qwen: the rows take the picture's M-RoPE positions, so the text goes on before the token count: a delta of 0 means they got lost)
SKIP: {
    skip 'no M-RoPE positions for this tower', 1 if $v->{kind} ne 'qwen';
    cmp_ok(ROCm::Inference::mm_rope_delta($m), '<', 0, "the picture's positions reached the engine");
}
my @two = (@one, { role => 'assistant', content => $r1->{text} }, { role => 'user', content => 'And the bottom half? One sentence.' });
my $r2 = ask(\@two, [ $red ]);
cmp_ok($r2->{stats}[0], '>', $r1->{stats}[1] - 40, "the next turn reuses $r2->{stats}[0] tokens, $r2->{stats}[1] prefilled: $r2->{text}");
is($r2->{read}, 0, 'and the tower reads nothing');
is($r2->{text}, fresh(\@two, [ $red ])->{text}, 'its answer is the one of a whole prefill');

# two pictures: the second one new
my @three = (@two, { role => 'assistant', content => $r2->{text} }, { role => 'user', content => [ @img ] });
ask(\@two, [ $red ]);
my $r3 = ask(\@three, [ $red, $blue ]);
cmp_ok($r3->{stats}[0], '>', $r1->{stats}[1] - 40, "a second picture in the chat: $r3->{stats}[0] tokens reused: $r3->{text}");
is($r3->{read}, 1, 'the tower reads the new picture alone');
is($r3->{text}, fresh(\@three, [ $red, $blue ])->{text}, 'its answer is the one of a whole prefill');

# another picture of the same size in the same place: the same tokens, not the same prompt
fresh(\@one, [ $red ]);
my $b = ask(\@one, [ $blue ]);
cmp_ok($b->{stats}[0], '<', $r1->{stats}[1] - 48, "another picture of the same size: $b->{stats}[0] tokens reused (the text before it at most): $b->{text}");
is($b->{read}, 1, 'the tower read it');
is($b->{text}, fresh(\@one, [ $blue ])->{text}, 'its answer is the one of a whole prefill');
isnt($b->{text}, $r1->{text}, 'and not the other picture\'s');

# a text chat after a picture chat: no image rows, no RoPE offset left
my @text = ({ role => 'user', content => "$long Name three colours of the rainbow. One sentence." });
my $t0 = fresh(\@text, []);
fresh(\@one, [ $red ]);
is(ask(\@text, [])->{text}, $t0->{text}, 'a text chat after a picture chat gives its own answer');

# in chunks (the server's --parallel), a chunk's end inside the picture; and cancelled part way
for my $chunk (64, 200) {
    ROCm::Inference::reset($m);
    my $c = chat_start($m, \@one, { %o, images => [ $red ], prefill_chunk => $chunk });
    1 while ($c->step)[1];
    is(($c->result)[0], $r1->{text}, "a prompt in chunks of $chunk: the same answer");
}
for my $steps (1, 3) {
    ROCm::Inference::reset($m);
    my $c = chat_start($m, \@one, { %o, images => [ $red ], prefill_chunk => 200 });
    $c->step for 1 .. $steps;
    undef $c;
    is(ask(\@text, [])->{text}, $t0->{text}, "a text chat after a picture chat cancelled at step $steps");
    ROCm::Inference::reset($m);
    $c = chat_start($m, \@one, { %o, images => [ $red ], prefill_chunk => 200 });
    $c->step for 1 .. $steps;
    undef $c;
    is(ask(\@one, [ $red ])->{text}, $r1->{text}, "and the picture chat again after it");
}

# the store: another sequence (and another process) resumes a chat with its pictures
store_open($m, $dir, 1);
fresh(\@two, [ $red ]);
my $s = fresh(\@two, [ $red ]);
cmp_ok($s->{stats}[0], '>=', 512, "from the store: $s->{stats}[0] tokens, $s->{stats}[1] prefilled");
is($s->{text}, $r2->{text}, 'the same answer');
my $sb = fresh(\@one, [ $blue ]);
cmp_ok($sb->{stats}[0], '<', $r1->{stats}[1] - 48, "another picture: $sb->{stats}[0] tokens from the store (the text before it at most)");
is($sb->{text}, $b->{text}, 'and its own answer');
is(fresh(\@text, [])->{text}, $t0->{text}, 'a text chat beside them in the store: its own answer');
store_close($m);
done_testing;
