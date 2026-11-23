#include "check.h"
#include "tape.h"

int main() {
    // input: records the value and gives each input its own slot
    Tape tape;
    Var x = input(tape, 3.0);
    Var y = input(tape, -1.5);
    check_close("tape has one record per input", 2.0, tape.records.size(), 0.0);
    check_close("x reads back its value", 3.0, value(x), 0.0);
    check_close("y reads back its value", -1.5, value(y), 0.0);
    check_close("y is the second record", 1.0, y.index, 0.0);
    check_close("y's slice starts after x's", 1.0, tape.records[y.index].offset, 0.0);
    check_close("x's gradient starts at zero", 0.0, tape.grads[0], 0.0);
    check_close("y's gradient starts at zero", 0.0, tape.grads[1], 0.0);

    // two tapes at once: recording on one leaves the other alone
    Tape other;
    Var z = input(other, 8.0);
    check_close("other tape has its own records", 1.0, other.records.size(), 0.0);
    check_close("first tape is unchanged", 2.0, tape.records.size(), 0.0);
    check_close("z reads from its own tape", 8.0, value(z), 0.0);
    check_close("x still reads from the first tape", 3.0, value(x), 0.0);

    // operator+: forward value and the record it appends
    Var s = x + y;
    check_close("x + y", 1.5, value(s), 0.0);
    // a copy, because a reference would dangle once later operations grow tape.records
    Record r = tape.records[s.index];
    check_close("x + y records ADD", ADD, r.op, 0.0);
    check_close("x + y records x as input a", x.index, r.a, 0.0);
    check_close("x + y records y as input b", y.index, r.b, 0.0);
    check_close("inputs record no input a", -1.0, tape.records[x.index].a, 0.0);
    check_close("x + x uses the same input twice", 6.0, value(x + x), 0.0);
    check_close("(x + y) + x feeds a result into another addition", 4.5, value(s + x), 0.0);

    // backward through ADD: gradients worked out by hand
    Tape g_tape;
    Var a = input(g_tape, 2.0);
    Var b = input(g_tape, 5.0);
    Var sum = a + b;
    backward(sum);
    check_close("d(a + b)/da = 1", 1.0, grad(a), 0.0);
    check_close("d(a + b)/db = 1", 1.0, grad(b), 0.0);
    check_close("output's own gradient is the seed 1", 1.0, grad(sum), 0.0);

    Var twice = a + a;
    backward(twice);
    check_close("d(a + a)/da = 2, both paths summed", 2.0, grad(a), 0.0);
    check_close("b is not in a + a, so its gradient is reset to 0", 0.0, grad(b), 0.0);

    Var chained = (a + b) + a;
    backward(chained);
    check_close("d((a + b) + a)/da = 2", 2.0, grad(a), 0.0);
    check_close("d((a + b) + a)/db = 1", 1.0, grad(b), 0.0);
    backward(chained);
    check_close("a second backward gives the same gradient, not double", 2.0, grad(a), 0.0);

    return failure_count() == 0 ? 0 : 1;
}
