src = open("/data/ws/dualrt/expert_server_gguf_v5.c").read()
hdr = open("v6_hdr.txt").read(); late = open("v6_late.txt").read()
def rep(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)
s = rep(src, "// Build: gcc -O3 -march=native -fopenmp expert_server_gguf.c -I<llama.cpp>/ggml/include -L<build>/bin -lggml-cpu -lggml-base -lm -lpthread\n", hdr)
s = rep(s, "\nint main(int argc, char **argv) {", late + "\nint main(int argc, char **argv) {")
s = rep(s, "    static float dy[16 * 160000];", "    if (late_start() < 0) return 1;   // v6: optional late lane (HF_LATE_PORT)\n    static float dy[16 * 160000];")
s = rep(s, "int c = accept(srv, NULL, NULL); if (c < 0) continue;", "int c = late_on ? accept_late_aware(srv) : accept(srv, NULL, NULL); if (c < 0) continue;")
s = rep(s, "do { if (readn(c, &b0, 1)) goto conn_done; } while (b0 == 0);", "do { if (late_on ? wait_first_byte(c, &b0) : readn(c, &b0, 1)) goto conn_done; } while (b0 == 0);")
open("expert_server_gguf_v6.c", "w").write(s)
