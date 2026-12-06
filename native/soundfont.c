#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <string.h>

#define TSF_IMPLEMENTATION
#include "tsf.h"

#define BANK_CAPSULE "bapu.SoundFont"

static void close_bank(PyObject *capsule)
{
    tsf_close(PyCapsule_GetPointer(capsule, BANK_CAPSULE));
}

static PyObject *open_bank(PyObject *self, PyObject *args)
{
    const char *data;
    Py_ssize_t size;
    if (!PyArg_ParseTuple(args, "y#", &data, &size))
        return NULL;
    if (size <= 0 || size > INT_MAX) {
        PyErr_SetString(PyExc_ValueError, "Invalid SoundFont size");
        return NULL;
    }

    tsf *bank = tsf_load_memory(data, (int)size);
    if (!bank) {
        PyErr_SetString(PyExc_ValueError, "Could not load the SoundFont");
        return NULL;
    }
    PyObject *capsule = PyCapsule_New(bank, BANK_CAPSULE, close_bank);
    if (!capsule)
        tsf_close(bank);
    return capsule;
}

static PyObject *render_note(PyObject *self, PyObject *args)
{
    PyObject *capsule, *output;
    int rate, program, pitch, duration;
    float velocity;
    if (!PyArg_ParseTuple(args, "OiiifiO", &capsule, &rate, &program, &pitch, &velocity,
                          &duration, &output))
        return NULL;
    tsf *bank = PyCapsule_GetPointer(capsule, BANK_CAPSULE);
    if (!bank)
        return NULL;
    int preset = tsf_get_presetindex(bank, 0, program);
    if (preset < 0 || pitch < 0 || pitch > 127 || rate <= 0 || !(velocity > 0 && velocity <= 1)) {
        PyErr_SetString(PyExc_ValueError, "Invalid SoundFont note");
        return NULL;
    }

    Py_buffer buffer;
    if (PyObject_GetBuffer(output, &buffer, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE) < 0)
        return NULL;
    const Py_ssize_t bytes_per_frame = 2 * sizeof(float);
    const Py_ssize_t frames = buffer.len / bytes_per_frame;
    if (strcmp(buffer.format, "f") || buffer.len % bytes_per_frame || frames > INT_MAX ||
        duration < 1 || duration > frames) {
        PyBuffer_Release(&buffer);
        PyErr_SetString(PyExc_ValueError, "Expected a float32 stereo note buffer");
        return NULL;
    }

    tsf *player = tsf_copy(bank);
    if (!player) {
        PyBuffer_Release(&buffer);
        return PyErr_NoMemory();
    }
    tsf_set_output(player, TSF_STEREO_INTERLEAVED, rate, -8.0f);
    float *pcm = buffer.buf;
    const int started = tsf_note_on(player, preset, pitch, velocity);
    if (started) {
        Py_BEGIN_ALLOW_THREADS
        tsf_render_float(player, pcm, duration, 0);
        tsf_note_off(player, preset, pitch);
        tsf_render_float(player, pcm + (size_t)duration * 2, (int)frames - duration, 0);
        Py_END_ALLOW_THREADS
    }
    tsf_close(player);
    PyBuffer_Release(&buffer);
    if (!started)
        return PyErr_NoMemory();
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"open_bank", open_bank, METH_VARARGS, "Load SoundFont bytes for sampled playback."},
    {"render_note", render_note, METH_VARARGS, "Render a note and its release into a stereo buffer."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "_soundfont",
    "TinySoundFont adapter for Bapu.",
    -1,
    methods
};

PyMODINIT_FUNC PyInit__soundfont(void)
{
    return PyModule_Create(&module);
}
