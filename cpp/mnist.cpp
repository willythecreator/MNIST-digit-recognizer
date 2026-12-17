#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static constexpr float MEAN = 0.1307f, STD = 0.3081f;

// layers

// 3x3 convolution, stride 1, padding 1 + bias + ReLU
// in: [cin][h][w] wt: [cout][cin][3][3] out: [cout][h][w]
static void conv3x3_relu(const float *in, int cin, int h, int w,
                         const float *wt, const float *bias, int cout, float *out)
{
    for (int co = 0; co < cout; ++co)
    {
        for (int y = 0; y < h; ++y)
        {
            for (int x = 0; x < w; ++x)
            {
                float acc = bias[co];
                for (int ci = 0; ci < cin; ++ci)
                {
                    const float *k = wt + (co * cin + ci) * 9;
                    const float *src = in + ci * h * w;
                    for (int ky = 0; ky < 3; ++ky)
                    {
                        int yy = y + ky - 1;
                        if (yy < 0 || yy >= h)
                            continue;
                        for (int kx = 0; kx < 3; ++kx)
                        {
                            int xx = x + kx - 1;
                            if (xx < 0 || xx >= w)
                                continue;
                            acc += k[ky * 3 + kx] * src[yy * w + xx];
                        }
                    }
                }
                out[(co * h + y) * w + x] = acc > 0.0f ? acc : 0.0f;
            }
        }
    }
}

// 2x2 max pooling, stride 2
static void maxpool2(const float *in, int c, int h, int w, float *out)
{
    int oh = h / 2, ow = w / 2;
    for (int ch = 0; ch < c; ++ch)
    {
        for (int y = 0; y < oh; ++y)
        {
            for (int x = 0; x < ow; ++x)
            {
                const float *p = in + (ch * h + 2 * y) * w + 2 * x;
                float m = std::max(std::max(p[0], p[1]), std::max(p[w], p[w + 1]));
                out[(ch * oh + y) * ow + x] = m;
            }
        }
    }
}

// fully connected layer: out = wt * in + bias   (wt: [nout][nin])
static void dense(const float *in, int nin, const float *wt, const float *bias,
                  int nout, float *out, bool relu)
{
    for (int o = 0; o < nout; ++o)
    {
        const float *row = wt + static_cast<size_t>(o) * nin;
        float acc = bias[o];
        for (int i = 0; i < nin; ++i)
            acc += row[i] * in[i];
        out[o] = (relu && acc < 0.0f) ? 0.0f : acc;
    }
}

// the network

struct Net
{
    std::vector<float> w1, b1, w2, b2, fw1, fb1, fw2, fb2;

    bool load(const char *path)
    {
        FILE *f = std::fopen(path, "rb");
        if (!f)
            return false;
        auto rd = [&](std::vector<float> &v, size_t n)
        {
            v.resize(n);
            return std::fread(v.data(), sizeof(float), n, f) == n;
        };
        // same order as export_weights.py
        bool ok = rd(w1, 32 * 1 * 3 * 3) && rd(b1, 32) && rd(w2, 64 * 32 * 3 * 3) && rd(b2, 64) && rd(fw1, 128 * 3136) && rd(fb1, 128) && rd(fw2, 10 * 128) && rd(fb2, 10);
        if (ok)
        { // the file must end exactly here
            char extra;
            ok = std::fread(&extra, 1, 1, f) == 0;
        }
        std::fclose(f);
        return ok;
    }

    // pixels: 784 floats in 0..1 (row-major 28x28), logits: 10 floats
    void forward(const float *pixels, float *logits) const
    {
        std::vector<float> x(784), a1(32 * 28 * 28), p1(32 * 14 * 14),
            a2(64 * 14 * 14), p2(64 * 7 * 7), h(128);
        for (int i = 0; i < 784; ++i)
            x[i] = (pixels[i] - MEAN) / STD;

        conv3x3_relu(x.data(), 1, 28, 28, w1.data(), b1.data(), 32, a1.data());
        maxpool2(a1.data(), 32, 28, 28, p1.data());
        conv3x3_relu(p1.data(), 32, 14, 14, w2.data(), b2.data(), 64, a2.data());
        maxpool2(a2.data(), 64, 14, 14, p2.data());
        dense(p2.data(), 64 * 7 * 7, fw1.data(), fb1.data(), 128, h.data(), true);
        dense(h.data(), 128, fw2.data(), fb2.data(), 10, logits, false);
    }
};

// check against PyTorch

int main(int argc, char **argv)
{
    const char *wpath = argc > 1 ? argv[1] : "weights.bin";
    const char *spath = argc > 2 ? argv[2] : "samples.bin";

    Net net;
    if (!net.load(wpath))
    {
        std::fprintf(stderr, "could not load %s (missing, or wrong size: rerun export_weights.py)\n", wpath);
        return 1;
    }
    FILE *f = std::fopen(spath, "rb");
    if (!f)
    {
        std::fprintf(stderr, "could not open %s\n", spath);
        return 1;
    }

    int n = 0, agree = 0, correct = 0;
    float worst = 0.0f;
    double total_ms = 0.0;
    std::vector<float> px(784), want(10), got(10);
    int32_t label = 0;

    while (std::fread(px.data(), sizeof(float), 784, f) == 784 &&
           std::fread(want.data(), sizeof(float), 10, f) == 10 &&
           std::fread(&label, sizeof(int32_t), 1, f) == 1)
    {
        auto t0 = std::chrono::steady_clock::now();
        net.forward(px.data(), got.data());
        auto t1 = std::chrono::steady_clock::now();
        total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        for (int i = 0; i < 10; ++i)
            worst = std::max(worst, std::fabs(got[i] - want[i]));
        int mine = static_cast<int>(std::max_element(got.begin(), got.end()) - got.begin());
        int theirs = static_cast<int>(std::max_element(want.begin(), want.end()) - want.begin());
        agree += (mine == theirs);
        correct += (mine == label);
        ++n;
    }
    std::fclose(f);

    if (n == 0)
    {
        std::fprintf(stderr, "no samples read\n");
        return 1;
    }
    std::printf("samples:                 %d\n", n);
    std::printf("max |logit difference|:  %.2e\n", worst);
    std::printf("same class as PyTorch:   %d/%d\n", agree, n);
    std::printf("accuracy on these:       %d/%d\n", correct, n);
    std::printf("avg time:                %.2f ms / image\n", total_ms / n);

    bool pass = worst < 1e-3f && agree == n;
    std::printf("%s\n", pass ? "PASS: C++ matches PyTorch" : "FAIL: outputs differ");
    return pass ? 0 : 2;
}