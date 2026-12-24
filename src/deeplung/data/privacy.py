"""Barreras técnicas para datos de pacientes.

Reducen errores, pero no sustituyen el aval ético, la revisión jurídica ni el protocolo
de anonimización. Ver docs/datos_clinicos.md.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

IDENTIFYING_KEYWORDS = frozenset(
    """
    PatientName PatientID OtherPatientIDs OtherPatientIDsSequence OtherPatientNames
    PatientBirthDate PatientBirthTime PatientBirthName PatientMotherBirthName PatientAddress
    PatientTelephoneNumbers PatientComments PatientInsurancePlanCodeSequence IssuerOfPatientID
    MilitaryRank Occupation AccessionNumber StudyID StudyDate SeriesDate AcquisitionDate
    ContentDate AcquisitionDateTime StudyTime SeriesTime AcquisitionTime ContentTime
    InstanceCreationDate InstanceCreationTime AdmissionID AdmittingDate AdditionalPatientHistory
    ReferringPhysicianName PerformingPhysicianName NameOfPhysiciansReadingStudy
    PhysiciansOfRecord RequestingPhysician OperatorsName InstitutionName InstitutionAddress
    InstitutionalDepartmentName StationName DeviceSerialNumber RequestAttributesSequence
    StudyComments ImageComments
    """.split()
)


class PrivacyError(RuntimeError):
    """Se intentó usar datos de pacientes sin cumplir las condiciones."""


@dataclass(frozen=True)
class DataPolicy:
    dataset: str
    is_clinical: bool
    approval_ref: str | None = None  # referencia del aval, nunca datos de pacientes


PUBLIC = {name: DataPolicy(name, is_clinical=False) for name in ("luna16", "lndb")}
# Conjuntos de cubos sacados de otro: heredan su política.
DERIVED = {"luna16_dificiles": "luna16"}

# Raíces de SeriesInstanceUID de conjuntos públicos que su archivo ya anonimizó. Sus campos de
# identidad traen valores ficticios (en LIDC-IDRI, PatientID «LIDC-IDRI-0721» y fechas del año
# 2000), así que los campos presentes no indican datos reales. Un estudio del hospital no lleva
# estas raíces. El punto final evita que una raíz más larga, como «...6001» seguido de «0.»,
# pase por buena.
PUBLIC_DICOM_ROOTS = {"1.3.6.1.4.1.14519.5.2.1.6279.6001.": "LIDC-IDRI (TCIA)"}


def policy_for(dataset: str) -> DataPolicy:
    source = DERIVED.get(dataset, dataset)
    if source not in PUBLIC:
        raise ValueError(f"{dataset}: conjunto no registrado como público")
    return PUBLIC[source]


def require_allowed(policy: DataPolicy) -> None:
    """Datos clínicos: solo con aval y en un equipo marcado como del hospital.

    El equipo se marca con DEEPLUNG_SITE=hospital. Por defecto se deniega, así que una GPU
    alquilada solo puede abrir conjuntos públicos.
    """
    if not policy.is_clinical:
        return
    if not (policy.approval_ref or "").strip():
        raise PrivacyError(f"{policy.dataset}: falta la referencia del aval escrito")
    if os.environ.get("DEEPLUNG_SITE") != "hospital":
        raise PrivacyError(f"{policy.dataset}: solo se puede abrir en un equipo del hospital")


def public_dicom_source(series_uid: str) -> str | None:
    """Nombre del conjunto público al que pertenece una serie DICOM, o None."""
    for root, name in PUBLIC_DICOM_ROOTS.items():
        if series_uid.startswith(root):
            return name
    return None


def _is_empty(value) -> bool:
    return value is None or (hasattr(value, "__len__") and len(value) == 0)


def remaining_identifiers(dataset) -> list[str]:
    """Lista los campos de riesgo que aún tienen valor en un Dataset de pydicom.

    Recorre también las secuencias anidadas y los campos privados. Devuelve nombres de
    campos, nunca valores. Una lista vacía no demuestra que el estudio esté anonimizado: no
    revisa los UID ni el texto escrito sobre la imagen.
    """
    found = set()
    for element in dataset.iterall():
        if _is_empty(element.value):
            continue
        if element.tag.is_private:
            found.add("PrivateTag")
        elif element.keyword in IDENTIFYING_KEYWORDS:
            found.add(element.keyword)
        elif element.keyword == "BurnedInAnnotation" and str(element.value).upper() != "NO":
            found.add("BurnedInAnnotation")
    return sorted(found)


def require_deidentified(dataset) -> None:
    fields = remaining_identifiers(dataset)
    if fields:
        raise PrivacyError("El DICOM conserva campos de riesgo: " + ", ".join(fields))
