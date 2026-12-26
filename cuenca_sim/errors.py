"""Excepciones tipadas para errores de GPU/OpenGL, red y validación de datos (.npz)."""
from __future__ import annotations


class CuencaSimError(RuntimeError):
    """Error base del simulador Cuenca 3D Cloud Observatory."""


class OpenGLRequirementError(CuencaSimError):
    """Se lanza cuando el hardware o driver no soporta OpenGL 4.3 Core (compute shaders)."""


class InvalidDatasetError(CuencaSimError, ValueError):
    """Se lanza cuando un archivo .npz falta, está corrupto o incumple el esquema esperado."""


class NetworkDataError(CuencaSimError):
    """Se lanza cuando falla la descarga/actualización de datos desde red en el pipeline."""
