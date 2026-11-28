#pragma once

// bytes the program holds right now
extern long long live_bytes;  
// the highest live_bytes has been since it was last reset
extern long long peak_bytes;   
// how many times new has been called
extern long long alloc_count;  
