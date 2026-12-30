export function matchesDinoKit({kitPin, kitVersion}, {coopOn, coopOff}) {
  return /^0\.1\.\d+$/.test(kitPin) && kitVersion === kitPin &&
    coopOn?.cooperative?.kitVersion === kitPin && coopOff?.cooperative?.kitVersion === kitPin;
}
