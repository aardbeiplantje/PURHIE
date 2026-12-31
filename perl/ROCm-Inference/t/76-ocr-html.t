use strict;
use warnings;
use utf8;
use Test::More;

use ROCm::Inference;

# ROCm::Inference::OCRChat::to_text: Surya's transcription (block headers and HTML) as the plain text the server returns.
# No model: the conversion is pure Perl.
binmode Test::More->builder->$_, ':encoding(UTF-8)' for qw(output failure_output todo_output);
my $t = \&ROCm::Inference::OCRChat::to_text;

is($t->(''), '', 'nothing gives nothing');
is($t->(undef), '', 'undef gives nothing');

my $hdr = '<|Section-Header|><|53|><|78|><|213|><|113|>';
is($t->("$hdr<h2>MOLENAARSSOEP</h2>"), 'MOLENAARSSOEP', 'a block header is removed, the heading kept');
is($t->("<|Text|><|1|><|2|><|3|><|4|><p>Een</p><|Text|><|5|><|6|><|7|><|8|><p>twee</p>"), "Een\n\ntwee",
   'two paragraphs, one empty line between them');
is($t->('<|Text|><p>a<br>b</p>'), "a\nb", 'br is a newline');
is($t->('<|Text|><p>x<b>bold</b> <i>it</i><sup>2</sup> <sub>0</sub> <span>s</span></p>'), 'xbold it2 0 s',
   'inline tags are dropped, their text kept');
is($t->('<|List-Group|><ul><li>een</li><li>twee</li></ul>'), "- een\n- twee", 'a ul is a list with "- "');
is($t->('<|List-Group|><ol><li>eerste</li><li>tweede</li></ol><p>na</p>'), "1. eerste\n2. tweede\n\nna",
   'an ol is numbered, the paragraph after it apart');
is($t->('<|List-Group|><ol><li>1. Throughput</li><li>2. Latency</li></ol>'), "1. Throughput\n2. Latency",
   'an ol item that begins with its number keeps the one number (not 1. 1. Throughput)');
is($t->('<|List-Group|><ol><li> 1) Throughput</li><li>Latency</li></ol>'), "1) Throughput\n2. Latency",
   'a ) after the number counts too; the item without one is numbered');
is($t->('<|List-Group|><ol><li><b>1.</b> Throughput</li></ol>'), '1. Throughput',
   'a number inside a tag of the item is the item\'s number');
is($t->('<|List-Group|><ol><li>2.5 kilo</li></ol>'), '1. 2.5 kilo',
   'a decimal number is not an item number: the marker is written');
is($t->('<|Text|><p>&amp; &lt;b&gt; &quot;q&quot; &#39;s&#39; &#x41; &nbsp;x</p>'), q{& <b> "q" 's' A x},
   'entities decoded (&amp; last)');
is($t->('<|Formula|><math>a<sup>2</sup> + b</math>'), '$a2 + b$', 'math as $...$, its tags dropped');
is($t->('<|Image|><|1|><|2|><|3|><|4|>'), '', 'an Image block without text is dropped');
is($t->('<|Figure|><|1|><|2|><|3|><|4|><p>Foto van de pan</p>'), 'Foto van de pan', 'a Figure with text is kept as its text');
is($t->('<|Page-Header|><p>Kop</p><|Page-Footer|><p>3</p>'), "Kop\n\n3", 'page header and footer kept as text');

# a table: the closing tags the model leaves out are added; data-cs / data-rs become colspan / rowspan; data-kind goes
my $tbl = '<|Table|><|1|><|2|><|3|><|4|><table><tr><td data-cs="2" data-kind="parent">Naam<td>Aantal'
    . '<tr><td data-rs="2">x<td>1<tr><td>2</table>';
is($t->($tbl),
   '<table><tr><td colspan="2">Naam</td><td>Aantal</td></tr><tr><td rowspan="2">x</td><td>1</td></tr><tr><td>2</td></tr></table>',
   'a table: closing tags, colspan and rowspan, no data-kind');
is($t->('<|Table|><table><tr><td>a</td></tr>'), '<table><tr><td>a</td></tr></table>', 'a table without its end is closed');

# a header without coordinates, and text before the first header
is($t->('voor<|Text|><p>na</p>'), "voor\n\nna", 'text before the first header is kept');
is($t->('<|Text|><p>a</p>' . "\n" . '<|Text|><p>b</p>'), "a\n\nb", 'a newline between blocks is not text');

done_testing;
