type AccountName = {first_name?:string;last_name?:string} | null | undefined;
export function faceAttendanceFeedback(response:{code?:string;message?:string}|undefined,account:AccountName):string {
  if(response?.code!=='FACE_NOT_MATCHED')return response?.message||'Attendance could not be verified. Please try again.';
  const name=[account?.first_name,account?.last_name].filter(Boolean).join(' ').trim()||'the student signed into this account';
  return `This face does not match the registered face for ${name}. No new attendance was saved. Please use your own account, or improve the lighting and try again.`;
}
