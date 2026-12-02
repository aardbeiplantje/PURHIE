#!/usr/bin/perl
# The prompt expansion's pure parts (lib/ROCm/Inference/Expand.pm): the prompt files, the chat messages, the answer's check and
# the size of a ratio. No model: the chat model's answer is the server's, checked by t/76-ocr.t style runs with a model.
use strict;
use warnings;
use Test::More;
use File::Temp qw(tempdir);
use ROCm::Inference::Expand qw(load_prompts render_messages parse_answer ratio_size ALLOWED_RATIOS);

my $dir = tempdir(CLEANUP => 1);
open my $sf, '>:encoding(UTF-8)', "$dir/system_prompt.txt" or die "$!";
print $sf "Reason first.\n\n";
close $sf;
open my $tf, '>:encoding(UTF-8)', "$dir/task_prompt.txt" or die "$!";
print $tf qq{Rewrite input_text.\nJSON: {{"expanded_caption":"X","aspect_ratio":"1:1"}}\ninput_text: {}\noutput_text:\n};
close $tf;

my $P = load_prompts($dir);
is($P->{system}, 'Reason first.', 'the system prompt, its trailing newlines removed');

my $msgs = render_messages($P, 'a cat');
is($msgs->[0]{role}, 'system', 'the system message comes first');
is($msgs->[1]{role}, 'user', 'then the user message');
is($msgs->[1]{content}, qq{Rewrite input_text.\nJSON: {"expanded_caption":"X","aspect_ratio":"1:1"}\ninput_text: a cat\noutput_text:\n},
   'the prompt goes in the placeholder, and {{ }} become single braces');
is(render_messages($P, 'a {{x}}')->[1]{content} =~ /input_text: a \{\{x\}\}/ ? 1 : 0, 1,
   'braces in the prompt itself are kept as typed');

my $bad = "$dir/bad";
mkdir $bad;
open my $bf, '>:encoding(UTF-8)', "$bad/system_prompt.txt" or die "$!";
print $bf "s\n";
close $bf;
open $bf, '>:encoding(UTF-8)', "$bad/task_prompt.txt" or die "$!";
print $bf "no placeholder here\n";
close $bf;
eval { load_prompts($bad) };
like($@, qr/no \{\} for the prompt/, 'a task without the placeholder is refused');

my ($ok, $why) = parse_answer(q({"expanded_caption":"A cat in a forest.","aspect_ratio":"1:1"}));
is_deeply($ok, { caption => 'A cat in a forest.', ratio => '1:1' }, 'a valid answer');
is($why, undef, 'no reason for a valid answer');

($ok) = parse_answer("  \n{\"expanded_caption\":\"  padded \\\"quoted\\\" caption  \",\"aspect_ratio\":\"16:9\"}\n ");
is($ok->{caption}, 'padded "quoted" caption', 'the caption is trimmed and its escapes read');
is($ok->{ratio}, '16:9', 'an allowed ratio');

for my $case (
    [ 'not JSON', 'this is prose' ],
    [ 'a fence', "```json\n{}\n```" ],
    [ 'an extra key', q({"expanded_caption":"x","aspect_ratio":"1:1","extra":1}) ],
    [ 'a missing key', q({"expanded_caption":"x"}) ],
    [ 'a ratio not allowed', q({"expanded_caption":"x","aspect_ratio":"4:1"}) ],
    [ 'an empty caption', q({"expanded_caption":"   ","aspect_ratio":"1:1"}) ],
    [ 'a caption not a string', q({"expanded_caption":["x"],"aspect_ratio":"1:1"}) ],
) {
    my ($r, $reason) = parse_answer($case->[1]);
    ok(!defined $r, "refused: $case->[0]");
    ok(defined $reason, "with a reason: $case->[0]");
}

is(scalar(my @r = ALLOWED_RATIOS), 10, 'the ten ratios of the template');

is(ratio_size('1:1'), '1024x1024', 'square: one megapixel');
is(ratio_size('16:9'), '1376x768', 'wide: both sides multiples of 32');
is(ratio_size('9:16'), '768x1376', 'tall');
is(ratio_size('3:2'), '1248x832', '3:2');
is(ratio_size('1:1', 2048 * 2048), '2048x2048', 'another area');

done_testing;
