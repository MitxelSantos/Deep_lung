# syntax=docker/dockerfile:1
#
# Anonimizador RSNA CTP (Clinical Trial Processor) para la cadena de prueba:
#   PACS simulado -> CTP (anonimiza) -> nodo de investigación (analiza)
#
# CTP es de la RSNA, con licencia RSNA-MIRC Public License 2.0, y no se guarda en este
# repositorio: la imagen descarga el instalador de un commit fijo y comprueba su huella. Aquí
# solo están la configuración (config.xml) y el perfil de anonimización, escritos para el
# protocolo del proyecto. Se construye y corre con docker compose, en el perfil «cadena»
# (ver docker-compose.yml y docs/datos_clinicos.md).

FROM eclipse-temurin:21.0.13.1_2-jre-noble

ARG CTP_COMMIT=dc89901e63aa2de4bdd066ff483dc82dd9983c25
ADD --checksum=sha256:17a1fc00236e6ffccf78a9aeeac974a675612b1ed9817edec1416deabbe60732 \
    https://raw.githubusercontent.com/johnperry/CTP/${CTP_COMMIT}/products/CTP-installer.jar \
    /tmp/CTP-installer.jar

# El instalador es un .jar (un zip) que trae la carpeta CTP/: se extrae sin ejecutarlo
RUN apt-get update \
    && apt-get install -y --no-install-recommends unzip \
    && unzip -q /tmp/CTP-installer.jar 'CTP/*' -d /opt \
    && rm /tmp/CTP-installer.jar \
    && apt-get purge -y unzip \
    && rm -rf /var/lib/apt/lists/*

COPY config.xml /opt/CTP/config.xml
COPY deeplung-anonimizador.script /opt/CTP/scripts/deeplung-anonimizador.script

# Usuario sin privilegios. CTP escribe sus carpetas de trabajo dentro de /opt/CTP; en /salida
# quedan la copia anonimizada y la cuarentena, y en /opt/CTP/tabla se monta la tabla de
# correspondencia (las dos existen aunque no se monten, para que CTP arranque igual).
RUN useradd --uid 1001 --no-create-home ctp \
    && mkdir -p /salida /opt/CTP/tabla \
    && chown -R ctp:ctp /opt/CTP /salida
USER ctp
WORKDIR /opt/CTP

# 1104: recepción DICOM. La interfaz web de CTP (8080) no se publica.
EXPOSE 1104

# Sin Runner.jar: CTP es el proceso principal, así docker stop lo detiene en orden.
# Poca memoria, porque el equipo de desarrollo tiene poca RAM libre.
ENTRYPOINT ["java", "-Xms128m", "-Xmx384m", "-jar", "libraries/CTP.jar"]
