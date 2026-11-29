#include <vector>

#include "allocator.h"
#include "check.h"

int main() {
    // a vector allocates through operator new behind the scenes, the same way the engines do
    long long live_before = live_bytes;
    long long count_before = alloc_count;
    {
        std::vector<double> v(100);
        check_close("vector of 100 doubles adds 800 live bytes", 800.0, live_bytes - live_before, 0.0);
        check_close("vector of 100 doubles is one allocation", 1.0, alloc_count - count_before, 0.0);
    }
    // the vector is destroyed at the closing brace, so delete must subtract exactly what new added
    check_close("live bytes return to the baseline after the vector is freed", 0.0, live_bytes - live_before, 0.0);

    // peak keeps the highest point even after memory is freed: 300 bytes were live at once, then 200
    peak_bytes = live_bytes;
    long long peak_start = live_bytes;
    char* a = new char[100];
    char* b = new char[200];
    delete[] a;
    check_close("live bytes drop to 200 after freeing the first block", 200.0, live_bytes - peak_start, 0.0);
    check_close("peak stays at 300 after freeing the first block", 300.0, peak_bytes - peak_start, 0.0);
    delete[] b;
    check_close("live bytes return to the baseline after freeing both", 0.0, live_bytes - peak_start, 0.0);

    return failure_count() == 0 ? 0 : 1;
}
