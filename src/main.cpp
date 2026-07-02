// Real-time black hole accretion disk simulation (CUDA + OpenGL interop).
// Particle positions live in a GL VBO that CUDA writes each frame.

#include <GLFW/glfw3.h>
#include <cuda_gl_interop.h>
#include "sim.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

#define CUCHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    exit(1); } } while (0)

// ------------------------------------------------------------ minimal GL loader
// glfw3.h pulls in GL/gl.h (GL 1.1); everything newer is loaded here.

typedef char GLchar;
typedef ptrdiff_t GLsizeiptr;

#define GL_ARRAY_BUFFER        0x8892
#define GL_DYNAMIC_DRAW        0x88E8
#define GL_FRAGMENT_SHADER     0x8B30
#define GL_VERTEX_SHADER       0x8B31
#define GL_COMPILE_STATUS      0x8B81
#define GL_LINK_STATUS         0x8B82
#define GL_PROGRAM_POINT_SIZE  0x8642
#define GL_FRAMEBUFFER         0x8D40
#define GL_COLOR_ATTACHMENT0   0x8CE0
#define GL_FRAMEBUFFER_COMPLETE 0x8CD5
#define GL_RGBA16F             0x881A
#define GL_TEXTURE0            0x84C0
#define GL_CLAMP_TO_EDGE       0x812F

#define GL_FUNC_LIST(F) \
    F(GLuint, glCreateShader, (GLenum)) \
    F(void,   glShaderSource, (GLuint, GLsizei, const GLchar* const*, const GLint*)) \
    F(void,   glCompileShader, (GLuint)) \
    F(void,   glGetShaderiv, (GLuint, GLenum, GLint*)) \
    F(void,   glGetShaderInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*)) \
    F(void,   glDeleteShader, (GLuint)) \
    F(GLuint, glCreateProgram, (void)) \
    F(void,   glAttachShader, (GLuint, GLuint)) \
    F(void,   glLinkProgram, (GLuint)) \
    F(void,   glGetProgramiv, (GLuint, GLenum, GLint*)) \
    F(void,   glGetProgramInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*)) \
    F(void,   glUseProgram, (GLuint)) \
    F(GLint,  glGetUniformLocation, (GLuint, const GLchar*)) \
    F(void,   glUniformMatrix4fv, (GLint, GLsizei, GLboolean, const GLfloat*)) \
    F(void,   glUniform1f, (GLint, GLfloat)) \
    F(void,   glUniform3f, (GLint, GLfloat, GLfloat, GLfloat)) \
    F(void,   glGenBuffers, (GLsizei, GLuint*)) \
    F(void,   glBindBuffer, (GLenum, GLuint)) \
    F(void,   glBufferData, (GLenum, GLsizeiptr, const void*, GLenum)) \
    F(void,   glDeleteBuffers, (GLsizei, const GLuint*)) \
    F(void,   glGenVertexArrays, (GLsizei, GLuint*)) \
    F(void,   glBindVertexArray, (GLuint)) \
    F(void,   glDeleteVertexArrays, (GLsizei, const GLuint*)) \
    F(void,   glEnableVertexAttribArray, (GLuint)) \
    F(void,   glVertexAttribPointer, (GLuint, GLint, GLenum, GLboolean, GLsizei, const void*)) \
    F(void,   glGenFramebuffers, (GLsizei, GLuint*)) \
    F(void,   glBindFramebuffer, (GLenum, GLuint)) \
    F(void,   glFramebufferTexture2D, (GLenum, GLenum, GLenum, GLuint, GLint)) \
    F(GLenum, glCheckFramebufferStatus, (GLenum)) \
    F(void,   glDeleteFramebuffers, (GLsizei, const GLuint*)) \
    F(void,   glActiveTexture, (GLenum)) \
    F(void,   glUniform1i, (GLint, GLint))

#define DECLARE_GL(ret, name, args) typedef ret (APIENTRY *PFN_##name) args; static PFN_##name name;
GL_FUNC_LIST(DECLARE_GL)

static void loadGL() {
#define LOAD_GL(ret, name, args) \
    name = (PFN_##name)glfwGetProcAddress(#name); \
    if (!name) { fprintf(stderr, "failed to load GL function %s\n", #name); exit(1); }
    GL_FUNC_LIST(LOAD_GL)
#undef LOAD_GL
}

// ------------------------------------------------------------ shaders

static const char* kVertSrc = R"(#version 330 core
layout(location = 0) in vec4 posBright;   // xyz position, w brightness [0,1]
layout(location = 1) in vec4 velU;        // xyz velocity (units of c), w internal energy
uniform mat4 uViewProj;
uniform float uPointScale;
uniform vec3 uCamPos;
uniform float uLensing;   // 0 off, 1 on
uniform float uPass;      // 0 = primary image, 1 = secondary image
out float vBright;
out float vG;      // relativistic frequency-shift factor g = E_obs / E_emit
out float vAtten;  // lensing magnification factor

const float BC = 5.1961524;   // photon-sphere critical impact parameter 3*sqrt(3) (r_s = 2)

// Deflection angle: weak-field 4/b plus a clamped strong-field divergence at b -> BC.
float alphaDef(float b) {
    b = max(b, BC * 1.0005);
    return 4.0 / b + 0.15 * BC / (b - BC);
}
float alphaDefD(float b) {   // d(alpha)/db
    b = max(b, BC * 1.0005);
    return -4.0 / (b * b) - 0.15 * BC / ((b - BC) * (b - BC));
}

void main() {
    vec3 P = posBright.xyz;
    vec3 C = uCamPos;
    vBright = posBright.w;
    vAtten = 1.0;

    vec3 d = P - C;
    float Ds = length(d);
    vec3 dn = d / Ds;

    // Gravitational redshift (Schwarzschild, r_s = 2) x special-relativistic Doppler.
    float r = max(length(P), 2.1);
    float gGrav = sqrt(max(1.0 - 2.0 / r, 0.02));
    vec3 beta = velU.xyz;
    float b2 = dot(beta, beta);
    if (b2 > 0.98) { beta *= sqrt(0.98 / b2); b2 = 0.98; }
    vG = gGrav * sqrt(1.0 - b2) / max(1.0 + dot(beta, dn), 0.05);

    // Thin-lens gravitational lensing: solve the lens equation for the apparent
    // image angle and rotate the particle to it within the camera-BH-particle
    // plane. The lens equation is monotone in impact parameter b, so a fixed
    // bisection is unconditionally stable (fixed-point iteration is not, near
    // the photon ring where alpha diverges).
    vec3 Pout = P;
    bool kill = false;
    if (uLensing > 0.5) {
        float Dl = length(C);                       // BH sits at the origin
        vec3 Ln = -C / Dl;                          // camera -> BH direction
        float ct = clamp(dot(dn, Ln), -1.0, 1.0);
        float thSrc = acos(ct);
        float fL = max(Ds * ct - Dl, 0.0) / Ds;     // lensing efficiency D_ls / D_s
        vec3 ep = dn - Ln * ct;                     // in-plane axis toward the particle
        float epl = length(ep);
        ep = (epl > 1e-5) ? ep / epl : normalize(cross(Ln, vec3(0.5772, 0.5774, 0.5776)));
        float invDl = 1.0 / Dl;

        if (fL > 0.002) {
            if (uPass < 0.5) {
                // Primary: thSrc = b/Dl - fL*alpha(b), increasing in b.
                float lo = BC * 1.001;
                float hi = thSrc * Dl + 8.0 * BC;
                for (int i = 0; i < 16; ++i) {
                    float mid = 0.5 * (lo + hi);
                    if (mid * invDl - fL * alphaDef(mid) < thSrc) lo = mid; else hi = mid;
                }
                float b = 0.5 * (lo + hi);
                float th = b * invDl;
                vAtten = clamp(invDl / max(abs(invDl + fL * alphaDefD(b)), 1e-5), 0.0, 4.0);
                Pout = C + (Ln * cos(th) + ep * sin(th)) * Ds;
            } else {
                // Secondary (light bending around the far side of the hole):
                // thSrc = fL*alpha(b) - b/Dl, decreasing in b. Root exists only
                // for sources close enough to alignment.
                float lo = BC * 1.001;
                float hi = lo + 4.0 * BC;
                if (fL * alphaDef(lo) - lo * invDl <= thSrc) {
                    kill = true;
                } else {
                    for (int i = 0; i < 16; ++i) {
                        float mid = 0.5 * (lo + hi);
                        if (fL * alphaDef(mid) - mid * invDl > thSrc) lo = mid; else hi = mid;
                    }
                    float b = 0.5 * (lo + hi);
                    float th = b * invDl;
                    vAtten = clamp(invDl / max(abs(fL * alphaDefD(b) - invDl), 1e-5), 0.0, 2.0);
                    if (vAtten < 0.004) kill = true;
                    Pout = C + (Ln * cos(th) - ep * sin(th)) * Ds;
                }
            }
        } else if (uPass > 0.5) {
            kill = true;    // foreground particles have no secondary image
        }
    } else if (uPass > 0.5) {
        kill = true;
    }

    gl_Position = kill ? vec4(0.0, 0.0, -3.0, 1.0) : uViewProj * vec4(Pout, 1.0);
    gl_PointSize = clamp(uPointScale / max(gl_Position.w, 0.1), 1.0, 28.0);
}
)";

static const char* kFragSrc = R"(#version 330 core
in float vBright;
in float vG;
in float vAtten;
out vec4 frag;
uniform float uExposure;
uniform float uRelStrength;

// dull red -> orange -> white -> blue-white, approximating a blackbody ramp
vec3 blackbody(float t) {
    vec3 c = mix(vec3(0.35, 0.07, 0.02), vec3(1.0, 0.45, 0.12), smoothstep(0.0, 0.35, t));
    c = mix(c, vec3(1.0, 0.95, 0.85), smoothstep(0.35, 0.7, t));
    c = mix(c, vec3(0.62, 0.75, 1.0),  smoothstep(0.7, 1.0, t));
    return c;
}

void main() {
    vec2 d = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(d, d);
    if (r2 > 1.0) discard;
    float a = exp(-3.5 * r2);
    float g = mix(1.0, vG, uRelStrength);
    float t = clamp(vBright * g, 0.0, 1.0);          // hue: blue/red shift
    float boost = clamp(g * g * g * g, 0.05, 8.0);   // intensity: bolometric beaming ~ g^4
    frag = vec4(blackbody(t) * (a * uExposure * (0.15 + vBright) * boost * vAtten), 1.0);
}
)";

// Fullscreen tonemap pass: particles render additively into an HDR target,
// then ACES + gamma maps it to the swapchain.
static const char* kPostVertSrc = R"(#version 330 core
out vec2 vUV;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    vUV = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";

static const char* kPostFragSrc = R"(#version 330 core
in vec2 vUV;
out vec4 frag;
uniform sampler2D uHdr;
vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}
void main() {
    frag = vec4(pow(aces(texture(uHdr, vUV).rgb), vec3(1.0 / 2.2)), 1.0);
}
)";

static GLuint compileShader(GLenum type, const char* src) {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetShaderInfoLog(sh, sizeof log, nullptr, log);
        fprintf(stderr, "shader compile error:\n%s\n", log);
        exit(1);
    }
    return sh;
}

static GLuint linkProgram(const char* vs, const char* fs) {
    GLuint v = compileShader(GL_VERTEX_SHADER, vs);
    GLuint f = compileShader(GL_FRAGMENT_SHADER, fs);
    GLuint prog = glCreateProgram();
    glAttachShader(prog, v);
    glAttachShader(prog, f);
    glLinkProgram(prog);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(prog, sizeof log, nullptr, log);
        fprintf(stderr, "program link error:\n%s\n", log);
        exit(1);
    }
    glDeleteShader(v);
    glDeleteShader(f);
    return prog;
}

// ------------------------------------------------------------ matrices (column-major)

static void matPerspective(float* m, float fovY, float aspect, float zn, float zf) {
    memset(m, 0, 16 * sizeof(float));
    float f = 1.0f / tanf(fovY * 0.5f);
    m[0] = f / aspect;
    m[5] = f;
    m[10] = (zf + zn) / (zn - zf);
    m[11] = -1.0f;
    m[14] = 2.0f * zf * zn / (zn - zf);
}

static void matLookAt(float* m, const float* eye, const float* at, const float* up) {
    float fwd[3] = {at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]};
    float fl = sqrtf(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]);
    for (int i = 0; i < 3; ++i) fwd[i] /= fl;
    float side[3] = {fwd[1] * up[2] - fwd[2] * up[1],
                     fwd[2] * up[0] - fwd[0] * up[2],
                     fwd[0] * up[1] - fwd[1] * up[0]};
    float sl = sqrtf(side[0] * side[0] + side[1] * side[1] + side[2] * side[2]);
    for (int i = 0; i < 3; ++i) side[i] /= sl;
    float u2[3] = {side[1] * fwd[2] - side[2] * fwd[1],
                   side[2] * fwd[0] - side[0] * fwd[2],
                   side[0] * fwd[1] - side[1] * fwd[0]};
    m[0] = side[0]; m[4] = side[1]; m[8]  = side[2];  m[12] = -(side[0]*eye[0] + side[1]*eye[1] + side[2]*eye[2]);
    m[1] = u2[0];   m[5] = u2[1];   m[9]  = u2[2];    m[13] = -(u2[0]*eye[0] + u2[1]*eye[1] + u2[2]*eye[2]);
    m[2] = -fwd[0]; m[6] = -fwd[1]; m[10] = -fwd[2];  m[14] =  (fwd[0]*eye[0] + fwd[1]*eye[1] + fwd[2]*eye[2]);
    m[3] = 0; m[7] = 0; m[11] = 0; m[15] = 1;
}

static void matMul(float* out, const float* a, const float* b) { // out = a * b
    float t[16];
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) {
            t[c * 4 + r] = 0;
            for (int k = 0; k < 4; ++k) t[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
        }
    memcpy(out, t, sizeof t);
}

// ------------------------------------------------------------ app state

struct App {
    SimState* sim = nullptr;
    float yaw = 0.6f, pitch = 0.38f, dist = 115.0f;
    double lastX = 0, lastY = 0;
    bool dragging = false;
    bool paused = false;
    int substeps = 6;
    float pointScale = 220.0f;
    float exposure = 1.0f;
    float relStrength = 1.0f;   // 0 = Newtonian look, 1 = full Doppler + redshift
    bool lensing = true;
};

static void onMouseButton(GLFWwindow* w, int button, int action, int) {
    App* app = (App*)glfwGetWindowUserPointer(w);
    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        app->dragging = (action == GLFW_PRESS);
        glfwGetCursorPos(w, &app->lastX, &app->lastY);
    }
}

static void onCursor(GLFWwindow* w, double x, double y) {
    App* app = (App*)glfwGetWindowUserPointer(w);
    if (app->dragging) {
        app->yaw   += (float)(x - app->lastX) * 0.005f;
        app->pitch += (float)(y - app->lastY) * 0.005f;
        if (app->pitch >  1.55f) app->pitch =  1.55f;
        if (app->pitch < -1.55f) app->pitch = -1.55f;
    }
    app->lastX = x; app->lastY = y;
}

static void onScroll(GLFWwindow* w, double, double dy) {
    App* app = (App*)glfwGetWindowUserPointer(w);
    app->dist *= powf(0.92f, (float)dy);
    if (app->dist < 8.0f)   app->dist = 8.0f;
    if (app->dist > 500.0f) app->dist = 500.0f;
}

static void onKey(GLFWwindow* w, int key, int, int action, int) {
    App* app = (App*)glfwGetWindowUserPointer(w);
    if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
    switch (key) {
        case GLFW_KEY_ESCAPE: glfwSetWindowShouldClose(w, 1); break;
        case GLFW_KEY_SPACE:  if (action == GLFW_PRESS) app->paused = !app->paused; break;
        case GLFW_KEY_COMMA:  if (app->substeps > 1)  app->substeps--; break;
        case GLFW_KEY_PERIOD: if (app->substeps < 32) app->substeps++; break;
        case GLFW_KEY_LEFT_BRACKET:  app->pointScale *= 0.9f;  break;
        case GLFW_KEY_RIGHT_BRACKET: app->pointScale *= 1.11f; break;
        case GLFW_KEY_MINUS: app->exposure *= 0.85f; break;
        case GLFW_KEY_EQUAL: app->exposure *= 1.18f; break;
        case GLFW_KEY_D:
            if (action == GLFW_PRESS) {
                app->relStrength = app->relStrength >= 1.0f ? 0.0f
                                 : app->relStrength >= 0.5f ? 1.0f : 0.5f;
                printf("relativistic shading strength: %.1f\n", app->relStrength);
            }
            break;
        case GLFW_KEY_G:
            if (action == GLFW_PRESS) {
                app->lensing = !app->lensing;
                printf("gravitational lensing: %s\n", app->lensing ? "on" : "off");
            }
            break;
        case GLFW_KEY_V:
            if (action == GLFW_PRESS && app->sim) {
                int sph = !app->sim->p.sph;
                simApplyMode(app->sim->p, sph);
                app->substeps = sph ? 3 : 6;
                printf("physics: %s\n", sph ? "SPH" : "legacy grid relaxation");
            }
            break;
    }
}

int main(int argc, char** argv) {
    int n = 0, benchTarget = 270;
    bool bench = false, sph = true;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) bench = true;
        else if (strcmp(argv[i], "--legacy") == 0) sph = false;
        else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) benchTarget = atoi(argv[++i]);
        else n = atoi(argv[i]);
    }
    if (n == 0) n = sph ? 1'000'000 : 2'000'000;
    if (n < 1024) n = 1024;

    if (!glfwInit()) { fprintf(stderr, "glfwInit failed\n"); return 1; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    if (bench) glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);

    GLFWwindow* win = glfwCreateWindow(1600, 1000, "Black Hole Accretion Disk", nullptr, nullptr);
    if (!win) { fprintf(stderr, "window creation failed\n"); return 1; }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(bench ? 0 : 1);
    loadGL();

    App app;
    glfwSetWindowUserPointer(win, &app);
    glfwSetMouseButtonCallback(win, onMouseButton);
    glfwSetCursorPosCallback(win, onCursor);
    glfwSetScrollCallback(win, onScroll);
    glfwSetKeyCallback(win, onKey);

    // Particle VBOs shared between GL and CUDA: positions (attrib 0) and
    // velocities (attrib 1, feeds the relativistic shading).
    GLuint vao = 0, vboPos = 0, vboVel = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vboPos);
    glBindBuffer(GL_ARRAY_BUFFER, vboPos);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)n * sizeof(float4), nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)0);
    glGenBuffers(1, &vboVel);
    glBindBuffer(GL_ARRAY_BUFFER, vboVel);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)n * sizeof(float4), nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)0);

    cudaGraphicsResource* cudaRes[2] = {nullptr, nullptr};
    CUCHECK(cudaGraphicsGLRegisterBuffer(&cudaRes[0], vboPos, cudaGraphicsRegisterFlagsNone));
    CUCHECK(cudaGraphicsGLRegisterBuffer(&cudaRes[1], vboVel, cudaGraphicsRegisterFlagsNone));

    auto mapParticles = [&](float4** posT, float4** vel) {
        size_t bytes = 0;
        CUCHECK(cudaGraphicsMapResources(2, cudaRes));
        CUCHECK(cudaGraphicsResourceGetMappedPointer((void**)posT, &bytes, cudaRes[0]));
        CUCHECK(cudaGraphicsResourceGetMappedPointer((void**)vel, &bytes, cudaRes[1]));
    };

    SimState sim;
    sim.p = simDefaultParams(n, sph ? 1 : 0);
    app.sim = &sim;
    app.substeps = sph ? 3 : 6;
    {
        float4 *posT = nullptr, *vel = nullptr;
        mapParticles(&posT, &vel);
        simInit(sim, posT, vel);
        CUCHECK(cudaGraphicsUnmapResources(2, cudaRes));
    }

    GLuint prog = linkProgram(kVertSrc, kFragSrc);
    GLint uViewProj    = glGetUniformLocation(prog, "uViewProj");
    GLint uPointScale  = glGetUniformLocation(prog, "uPointScale");
    GLint uExposure    = glGetUniformLocation(prog, "uExposure");
    GLint uCamPos      = glGetUniformLocation(prog, "uCamPos");
    GLint uRelStrength = glGetUniformLocation(prog, "uRelStrength");
    GLint uLensing     = glGetUniformLocation(prog, "uLensing");
    GLint uPass        = glGetUniformLocation(prog, "uPass");

    GLuint postProg = linkProgram(kPostVertSrc, kPostFragSrc);
    GLint uHdr = glGetUniformLocation(postProg, "uHdr");
    GLuint postVao = 0;
    glGenVertexArrays(1, &postVao);   // empty VAO for the fullscreen triangle

    // HDR render target, recreated on resize.
    GLuint fbo = 0, hdrTex = 0;
    int hdrW = 0, hdrH = 0;
    glGenFramebuffers(1, &fbo);
    glGenTextures(1, &hdrTex);
    auto ensureHdrTarget = [&](int w, int h) {
        if (w == hdrW && h == hdrH) return;
        hdrW = w; hdrH = h;
        glBindTexture(GL_TEXTURE_2D, hdrTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, w, h, 0, GL_RGBA, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, hdrTex, 0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            fprintf(stderr, "HDR framebuffer incomplete\n");
            exit(1);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    };

    glEnable(GL_PROGRAM_POINT_SIZE);
    glBlendFunc(GL_ONE, GL_ONE);   // additive: overlapping gas glows brighter
    glDisable(GL_DEPTH_TEST);

    printf("Black hole accretion disk — %d particles — %s physics\n",
           n, sph ? "SPH" : "legacy");
    printf("controls: drag = orbit | scroll = zoom | space = pause | , . = time step | [ ] = point size | - = / + = exposure | d = relativity | g = lensing | v = physics mode | esc = quit\n");

    double tPrev = glfwGetTime(), tTitle = tPrev;
    double simMs = 0.0;
    int frames = 0, benchFrames = 0;

    while (!glfwWindowShouldClose(win)) {
        if (!app.paused) {
            double t0 = glfwGetTime();
            float4 *posT = nullptr, *vel = nullptr;
            mapParticles(&posT, &vel);
            simStep(sim, posT, vel, app.substeps);
            CUCHECK(cudaDeviceSynchronize());
            CUCHECK(cudaGraphicsUnmapResources(2, cudaRes));
            simMs += (glfwGetTime() - t0) * 1000.0;
        }

        int fbw = 0, fbh = 0;
        glfwGetFramebufferSize(win, &fbw, &fbh);
        if (fbw < 1) fbw = 1;
        if (fbh < 1) fbh = 1;
        ensureHdrTarget(fbw, fbh);

        float eye[3] = {app.dist * cosf(app.pitch) * cosf(app.yaw),
                        app.dist * cosf(app.pitch) * sinf(app.yaw),
                        app.dist * sinf(app.pitch)};
        float at[3] = {0, 0, 0}, up[3] = {0, 0, 1};
        float view[16], proj[16], viewProj[16];
        matLookAt(view, eye, at, up);
        matPerspective(proj, 0.9f, (float)fbw / (float)fbh, 0.5f, 2000.0f);
        matMul(viewProj, proj, view);

        // Pass 1(+2): particles, additively blended into the HDR target.
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glViewport(0, 0, fbw, fbh);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glEnable(GL_BLEND);
        glUseProgram(prog);
        glUniformMatrix4fv(uViewProj, 1, GL_FALSE, viewProj);
        glUniform1f(uPointScale, app.pointScale * (float)fbh / 1000.0f);
        glUniform1f(uExposure, app.exposure);
        glUniform3f(uCamPos, eye[0], eye[1], eye[2]);
        glUniform1f(uRelStrength, app.relStrength);
        glUniform1f(uLensing, app.lensing ? 1.0f : 0.0f);
        glBindVertexArray(vao);
        glUniform1f(uPass, 0.0f);
        glDrawArrays(GL_POINTS, 0, n);
        if (app.lensing) {
            glUniform1f(uPass, 1.0f);
            glDrawArrays(GL_POINTS, 0, n);
        }

        // Tonemap to the swapchain.
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, fbw, fbh);
        glDisable(GL_BLEND);
        glUseProgram(postProg);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, hdrTex);
        glUniform1i(uHdr, 0);
        glBindVertexArray(postVao);
        glDrawArrays(GL_TRIANGLES, 0, 3);

        glfwSwapBuffers(win);
        glfwPollEvents();
        frames++;

        double now = glfwGetTime();
        if (now - tTitle > 0.5 && frames > 0) {
            char title[256];
            snprintf(title, sizeof title,
                     "Black Hole Accretion Disk [%s] — %.1fM particles — %.0f FPS — sim %.2f ms/frame — substeps %d%s",
                     sim.p.sph ? "SPH" : "legacy", n / 1e6, frames / (now - tTitle),
                     simMs / frames, app.substeps, app.paused ? " — PAUSED" : "");
            glfwSetWindowTitle(win, title);
            tTitle = now; frames = 0; simMs = 0.0;
        }

        if (bench) {
            benchFrames++;
            if (benchFrames == benchTarget) {
                double dtAll = now - tPrev;
                printf("bench: %d frames in %.2f s (%.1f FPS), %d particles, %d substeps/frame, %s physics\n",
                       benchFrames, dtAll, benchFrames / dtAll, n, app.substeps,
                       sim.p.sph ? "SPH" : "legacy");
                {   // sanity: sample particle state for NaNs / runaway radii
                    float4 *posT = nullptr, *vel = nullptr;
                    mapParticles(&posT, &vel);
                    int m = n < 100000 ? n : 100000;
                    std::vector<float4> smp(m);
                    CUCHECK(cudaMemcpy(smp.data(), posT, m * sizeof(float4), cudaMemcpyDeviceToHost));
                    CUCHECK(cudaGraphicsUnmapResources(2, cudaRes));
                    int nanCnt = 0;
                    double rSum = 0.0;
                    for (int i = 0; i < m; ++i) {
                        float r = sqrtf(smp[i].x * smp[i].x + smp[i].y * smp[i].y + smp[i].z * smp[i].z);
                        if (!std::isfinite(r)) nanCnt++; else rSum += r;
                    }
                    printf("bench sanity: %d/%d non-finite, mean r = %.1f (disk spans %.1f..%.1f)\n",
                           nanCnt, m, rSum / (m - nanCnt + 1), sim.p.rIn, sim.p.rInject);
                }
                break;
            }
        }
    }

    cudaGraphicsUnregisterResource(cudaRes[0]);
    cudaGraphicsUnregisterResource(cudaRes[1]);
    simDestroy(sim);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &hdrTex);
    glDeleteBuffers(1, &vboPos);
    glDeleteBuffers(1, &vboVel);
    glDeleteVertexArrays(1, &vao);
    glDeleteVertexArrays(1, &postVao);
    glfwDestroyWindow(win);
    glfwTerminate();
    return 0;
}
