#!/usr/bin/perl
# The machine's temperatures and power, for the log: a crash of the whole machine leaves no other trace of them.
#
#   temps.pl [--file FILE] [--sys DIR] [--proc DIR] [--every SECONDS] [--idle SECONDS]
#
# A line every 5 seconds while the GPU works or the chip is warm (75 C), else one every 5 minutes: the highest CPU and GPU
# temperature since the last line, the highest power, the GPU's load and clock, the free memory. The lines go to the standard output
# (docker's log) and, with --file, to a file that is synced to the disk after each line: a machine that resets loses what is not.
# When the file's last line is from another boot of the machine, its last readings are printed first. app.sh runs it beside the server.
use strict;
use warnings;
use Getopt::Long ();
use IO::Handle ();
use POSIX ();
use Time::HiRes ();

my %o = (sys => '/sys', proc => '/proc', every => 5, idle => 300);
Getopt::Long::GetOptions(\%o, 'file=s', 'sys=s', 'proc=s', 'every=f', 'idle=f') or die "temps.pl: bad options\n";
my $WARM = 75;               # C: a line every --every seconds from here on, also with the GPU idle
my $BUSY = 10;               # percent of the GPU
my $MAX  = 5_000_000;        # bytes of the file before it is moved to FILE.1
my $SHOW = 12;               # lines of the boot before that are printed

$| = 1;
my $stop = 0;
$SIG{TERM} = $SIG{INT} = sub { $stop = 1 };

sub value {
    my ($f) = @_;
    open(my $fh, '<', $f) or return undef;
    my $v = <$fh>;
    close($fh);
    return undef unless defined $v;
    chomp $v;
    return $v;
}
sub number { my $v = value($_[0]); return defined $v && $v =~ m/\A-?\d+\z/ ? $v : undef }
sub say_line { print "temps: $_[0]\n" }

# the sensors by the driver's name (the numbers of hwmon change from boot to boot)
my %dir;
for my $h (sort glob("$o{sys}/class/hwmon/hwmon*")) {
    my $n = value("$h/name") // next;
    $dir{$n} //= $h;
}
my ($card) = grep {defined number("$_/gpu_busy_percent")} sort glob("$o{sys}/class/drm/card*/device");
if (!$dir{k10temp} and !$dir{amdgpu}) {
    say_line("no sensor of the CPU (k10temp) or the GPU (amdgpu) under $o{sys}: no temperatures are logged");
    exit 0;
}
my $boot = value("$o{proc}/sys/kernel/random/boot_id") // 'unknown';

my $out;
sub open_file {
    return unless defined $o{file};
    if (!open($out, '>>', $o{file})) {
        say_line("cannot write $o{file}: $!: the temperatures are in this log only");
        undef $out;
    }
    return;
}
sub to_file {
    my ($line) = @_;
    return unless $out;
    if (-s $out > $MAX) {
        close($out) or say_line("closing $o{file}: $!");
        rename($o{file}, "$o{file}.1") or say_line("cannot rename $o{file}: $!");
        open_file();
        return unless $out;
        print {$out} "boot $boot\n" or say_line("cannot write $o{file}: $!");
    }
    if (!(print {$out} "$line\n") or !$out->flush or !$out->sync) {
        say_line("cannot write $o{file}: $!: the temperatures are in this log only");
        close($out);
        undef $out;
    }
    return;
}

# what the file has of the boot before this one
if (defined $o{file} and open(my $fh, '<', $o{file})) {
    my ($was, $clean, @last);
    while (my $l = <$fh>) {
        chomp $l;
        if ($l =~ m/\Aboot (\S+)/) { $was = $1; $clean = 0; next }
        if ($l =~ m/ stopped\z/) { $clean = 1; next }
        $clean = 0;
        push @last, $l;
        shift @last if @last > $SHOW;
    }
    close($fh);
    if (defined $was and $was ne $boot and @last) {
        say_line("the machine was started again since; ".($clean ? 'the server had been stopped before'
            : 'nothing had stopped the server before (a crash or a reset of the machine)').'. The last temperatures then:');
        say_line("  $_") for @last;
    }
}
open_file();
to_file("boot $boot");

my (%max, $said);
my $next = Time::HiRes::time() + $o{every};
while (!$stop) {
    my %now = (
        cpu  => $dir{k10temp} ? number("$dir{k10temp}/temp1_input") : undef,
        gpu  => $dir{amdgpu} ? number("$dir{amdgpu}/temp1_input") : undef,
        watt => $dir{amdgpu} ? number("$dir{amdgpu}/power1_average") // number("$dir{amdgpu}/power1_input") : undef,
        busy => $card ? number("$card/gpu_busy_percent") : undef,
        mhz  => $dir{amdgpu} ? number("$dir{amdgpu}/freq1_input") : undef,
    );
    for my $k (keys %now) {
        $max{$k} = $now{$k} if defined $now{$k} and (!defined $max{$k} or $now{$k} > $max{$k});
    }
    my $t = Time::HiRes::time();
    if ($t >= $next) {
        $next = $t + $o{every};
        my $hot = (sort {$b <=> $a} map {$_ // 0} @max{qw(cpu gpu)})[0] / 1000;
        if (!defined $said or ($max{busy} // 0) >= $BUSY or $hot >= $WARM or $t - $said >= $o{idle}) {
            my $free;
            if (open(my $m, "<", "$o{proc}/meminfo")) {
                while (my $l = <$m>) { $free = $1 if $l =~ m{\AMemAvailable:\s+(\d+)} }
                close($m);
            }
            my $f = sub { my ($k, $div, $unit) = @_; return defined $max{$k} ? sprintf('%.0f%s', $max{$k} / $div, $unit) : '-' };
            my $line = POSIX::strftime('%Y-%m-%d %H:%M:%S', localtime($t)).' CPU '.$f->(cpu => 1000, ' C').', GPU '.$f->(gpu => 1000, ' C')
                .', '.$f->(watt => 1e6, ' W').', GPU busy '.$f->(busy => 1, '%').' at '.$f->(mhz => 1e6, ' MHz')
                .', free memory '.(defined $free ? sprintf('%.0f GB', $free / 1048576) : '-');
            say_line($line);
            to_file($line);
            $said = $t;
        }
        %max = ();
    }
    Time::HiRes::sleep(1 < $o{every} ? 1 : $o{every});
}
to_file(POSIX::strftime('%Y-%m-%d %H:%M:%S', localtime()).' stopped');
