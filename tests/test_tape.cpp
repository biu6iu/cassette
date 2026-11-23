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

    return failure_count() == 0 ? 0 : 1;
}
